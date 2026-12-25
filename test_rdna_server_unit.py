#!/usr/bin/env python3
"""Pure-CPU Unit, Property & Adversarial Boundary Tests for rdna_server.py (v2.14.6) and smoke_chat_27b.py."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import llguidance
from fastapi.testclient import TestClient

import check_engine_health as ceh
import rdna_server as rs
from smoke_chat_27b import Qwen35GGUFTokenizer


class TestPhraseRulesNormalization(unittest.TestCase):
    def test_defaults_and_valid(self) -> None:
        d = rs.normalize_phrase_rules(None)
        self.assertEqual(d["enabled"], False)
        self.assertEqual(d["ban"], [])
        self.assertEqual(d["replace"], {})
        self.assertEqual(d["fields"], [])
        self.assertEqual(d["apply_to_plain_text"], True)
        self.assertEqual(d["max_replacements"], 16)

        v = rs.normalize_phrase_rules({
            "enabled": True,
            "ban": ["[cues", "", "[cues"],
            "replace": {"哈哈哈": "[laughs]", "same": "same", "": "x", "y": ""},
            "fields": [" reply ", ""],
            "apply_to_plain_text": False,
            "max_replacements": 8,
        })
        self.assertTrue(v["enabled"])
        self.assertEqual(v["ban"], ["[cues"])
        self.assertEqual(v["replace"], {"哈哈哈": "[laughs]"})
        self.assertEqual(v["fields"], ["reply"])
        self.assertFalse(v["apply_to_plain_text"])
        self.assertEqual(v["max_replacements"], 8)

    def test_strict_rejects_falsy_and_wrong_types(self) -> None:
        bad_payloads: List[Any] = [
            "not-a-dict",
            123,
            {"enabled": "false"},
            {"enabled": 1},
            {"apply_to_plain_text": "true"},
            {"ban": False},
            {"ban": ""},
            {"ban": [123]},
            {"replace": False},
            {"replace": ["a"]},
            {"replace": {"k": 1}},
            {"fields": 0},
            {"fields": [None]},
            {"max_replacements": True},
            {"max_replacements": 0},
            {"max_replacements": -5},
            {"max_replacements": 65},
            {"max_replacements": 1.5},
            {"max_replacements": float("nan")},
            {"max_replacements": float("inf")},
            {"ban": [f"p{i}" for i in range(129)]},
            {"ban": ["x" * 129]},
            {"replace": {f"k{i}": f"v{i}" for i in range(257)}},
            {"replace": {"a" * 129: "b"}},
        ]
        for bad in bad_payloads:
            with self.subTest(payload=bad):
                with self.assertRaises(ValueError):
                    rs.normalize_phrase_rules(bad)


class TestFieldPathMatchingAndSchemaBan(unittest.TestCase):
    def setUp(self) -> None:
        self.btok = llguidance.LLTokenizer("byte")

    def _compile_and_check(
        self,
        name: str,
        params: Dict[str, Any],
        ban: List[str],
        fields: List[str],
        ok_samples: List[str],
        bad_samples: List[str],
        strict_ban_bounds: bool = True,
    ) -> None:
        tools = [{"type": "function", "function": {"name": name, "parameters": params}}]
        lark = rs.build_tool_call_lark(
            tools, "required", ban_phrases=ban, ban_fields=fields, strict_ban_bounds=strict_ban_bounds
        )
        ir = llguidance.LLMatcher.grammar_from_lark(lark)
        m_chk = llguidance.LLMatcher(self.btok, ir)
        self.assertFalse(m_chk.is_error(), f"Grammar compile failed for {name}: {m_chk.get_error()}\n{lark}")

        def accepts(txt: str) -> bool:
            m = llguidance.LLMatcher(self.btok, ir)
            for b in txt.encode("utf-8"):
                if not m.consume_token(b):
                    return False
            return m.is_accepting()

        for s in ok_samples:
            self.assertTrue(accepts(s), f"{name} unexpectedly rejected valid sample: {s!r}")
        for s in bad_samples:
            self.assertFalse(accepts(s), f"{name} unexpectedly accepted banned/invalid sample: {s!r}")

    def test_field_path_matches_string_arrays_and_nested_paths(self) -> None:
        self.assertTrue(rs._field_path_matches(["replies", "[]"], {"replies"}))
        self.assertTrue(rs._field_path_matches(["segments", "[]", "reply"], {"reply"}))
        self.assertTrue(rs._field_path_matches(["segments", "[]", "reply"], {"segments[].reply"}))
        self.assertTrue(rs._field_path_matches(["segments", "[]", "reply"], {"segments.reply"}))
        self.assertTrue(rs._field_path_matches(["segments", "[]", "reply"], {"segments[].*"}))
        self.assertTrue(rs._field_path_matches(["segments", "[]", "reply"], {"segments[]"}))
        self.assertFalse(rs._field_path_matches(["segments", "[]", "expression"], {"reply"}))
        self.assertFalse(rs._field_path_matches(["segments", "[]", "cues", "[]"], {"segments"}))
        self.assertFalse(rs._field_path_matches(["segments_alt", "[]", "reply"], {"segments[]"}))

    def test_optional_mixed_object_allows_whitespace_before_comma(self) -> None:
        self._compile_and_check(
            "opt_mix",
            {
                "type": "object",
                "properties": {
                    "payload": {
                        "type": "object",
                        "properties": {
                            "opt_a": {"type": "string"},
                            "reply": {"type": "string"},
                            "opt_b": {"type": "integer"},
                        },
                        "required": ["reply"],
                    }
                },
                "required": ["payload"],
            },
            ban=["[cues"],
            fields=["reply"],
            ok_samples=[
                '<tool_call>\n<function=opt_mix>\n<parameter=payload>\n{"reply": "hi"}\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=opt_mix>\n<parameter=payload>\n{"opt_a": "x" , "reply": "hi" , "opt_b": 2}\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=opt_mix>\n<parameter=payload>\n{"opt_a": "[cues ok here", "reply": "clean"}\n</parameter>\n</function>\n</tool_call>',
            ],
            bad_samples=[
                '<tool_call>\n<function=opt_mix>\n<parameter=payload>\n{"reply": "[cues:bad]"}\n</parameter>\n</function>\n</tool_call>',
            ],
        )

    def test_string_array_ban_enforced(self) -> None:
        self._compile_and_check(
            "arr_str",
            {
                "type": "object",
                "properties": {
                    "replies": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
                },
                "required": ["replies"],
            },
            ban=["[cues"],
            fields=["replies"],
            ok_samples=[
                '<tool_call>\n<function=arr_str>\n<parameter=replies>\n["hello" , "world"]\n</parameter>\n</function>\n</tool_call>',
            ],
            bad_samples=[
                '<tool_call>\n<function=arr_str>\n<parameter=replies>\n["[cues:1"]\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=arr_str>\n<parameter=replies>\n["ok", "[cues:2"]\n</parameter>\n</function>\n</tool_call>',
            ],
        )

    def test_anyof_nullable_and_top_level_ref_ban(self) -> None:
        self._compile_and_check(
            "anyof_obj",
            {
                "type": "object",
                "properties": {
                    "seg": {
                        "anyOf": [
                            {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]},
                            {"type": "null"},
                        ]
                    }
                },
                "required": ["seg"],
            },
            ban=["[cues"],
            fields=["reply"],
            ok_samples=[
                '<tool_call>\n<function=anyof_obj>\n<parameter=seg>\n{"reply": "ok"}\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=anyof_obj>\n<parameter=seg>\nnull\n</parameter>\n</function>\n</tool_call>',
            ],
            bad_samples=[
                '<tool_call>\n<function=anyof_obj>\n<parameter=seg>\n{"reply": "[cues"}\n</parameter>\n</function>\n</tool_call>',
            ],
        )

        self._compile_and_check(
            "ref_param",
            {
                "type": "object",
                "$defs": {
                    "Seg": {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]}
                },
                "properties": {"seg": {"$ref": "#/$defs/Seg"}},
                "required": ["seg"],
            },
            ban=["[cues"],
            fields=["reply"],
            ok_samples=[
                '<tool_call>\n<function=ref_param>\n<parameter=seg>\n{"reply": "ok"}\n</parameter>\n</function>\n</tool_call>',
            ],
            bad_samples=[
                '<tool_call>\n<function=ref_param>\n<parameter=seg>\n{"reply": "[cues"}\n</parameter>\n</function>\n</tool_call>',
            ],
        )

    def test_array_cardinality_matrix_and_invalid_bounds(self) -> None:
        for min_i, max_i in [
            (0, 0), (0, 1), (0, 2), (0, None),
            (1, 1), (1, 2), (1, 3), (1, None),
            (2, 2), (2, 3), (2, None),
        ]:
            arr_schema: Dict[str, Any] = {
                "type": "array",
                "minItems": min_i,
                "items": {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]},
            }
            if max_i is not None:
                arr_schema["maxItems"] = max_i
            params = {"type": "object", "properties": {"segments": arr_schema}, "required": ["segments"]}
            ok_s: List[str] = []
            bad_s: List[str] = []
            for cnt in (0, 1, 2, 3):
                body = "[" + ", ".join('{"reply": "ok"}' for _ in range(cnt)) + "]"
                full = f"<tool_call>\n<function=mat>\n<parameter=segments>\n{body}\n</parameter>\n</function>\n</tool_call>"
                if cnt >= min_i and (max_i is None or cnt <= max_i):
                    ok_s.append(full)
                else:
                    bad_s.append(full)
            if max_i is None or max_i >= 1:
                cnt_ban = max(1, min_i)
                body_b = "[" + ", ".join('{"reply": "[cues"}' for _ in range(cnt_ban)) + "]"
                bad_s.append(f"<tool_call>\n<function=mat>\n<parameter=segments>\n{body_b}\n</parameter>\n</function>\n</tool_call>")
            with self.subTest(min_i=min_i, max_i=max_i):
                self._compile_and_check("mat", params, ban=["[cues"], fields=["reply"], ok_samples=ok_s, bad_samples=bad_s)

        # Invalid minItems > maxItems must raise ValueError rather than silently widening maxItems
        with self.assertRaises(ValueError):
            rs.build_tool_call_lark(
                [{
                    "type": "function",
                    "function": {
                        "name": "bad_bounds",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "segments": {
                                    "type": "array",
                                    "minItems": 3,
                                    "maxItems": 1,
                                    "items": {"type": "object", "properties": {"reply": {"type": "string"}}},
                                }
                            },
                            "required": ["segments"],
                        },
                    },
                }],
                "required",
                ban_phrases=["[cues"],
                ban_fields=["reply"],
            )

    def test_string_length_bounds_and_implicit_object_type_and_json_schema_ban(self) -> None:
        # 1. Implicit object schema (properties without explicit "type": "object") + minLength/maxLength preserved under ban!
        self._compile_and_check(
            "len_and_implicit",
            {
                "type": "object",
                "properties": {
                    "payload": {
                        "properties": {
                            "reply": {"type": "string", "minLength": 5, "maxLength": 8},
                        },
                        "required": ["reply"],
                    }
                },
                "required": ["payload"],
            },
            ban=["[cues"],
            fields=["reply"],
            ok_samples=[
                '<tool_call>\n<function=len_and_implicit>\n<parameter=payload>\n{"reply": "hello"}\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=len_and_implicit>\n<parameter=payload>\n{"reply": "12345678"}\n</parameter>\n</function>\n</tool_call>',
            ],
            bad_samples=[
                '<tool_call>\n<function=len_and_implicit>\n<parameter=payload>\n{"reply": "hi"}\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=len_and_implicit>\n<parameter=payload>\n{"reply": "123456789"}\n</parameter>\n</function>\n</tool_call>',
                '<tool_call>\n<function=len_and_implicit>\n<parameter=payload>\n{"reply": "[cues"}\n</parameter>\n</function>\n</tool_call>',
            ],
        )

        # Large maxLength (>= 200) under ban complement:
        # - strict_ban_bounds=True (explicit per-request phrase_rules) fails closed with _UnsupportedBanSchemaBoundError
        # - strict_ban_bounds=False (server default phrase_rules) relaxes >32 regex bound while KEEPING ban active
        #   without triggering llguidance LexerTooComplex (regression test for v2.15.0 Q13/Q21/Q22)
        for max_l in (200, 500):
            params_large = {
                "type": "object",
                "properties": {
                    "segments": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "reply": {"type": "string", "minLength": 1, "maxLength": max_l},
                            },
                            "required": ["reply"],
                        },
                    }
                },
                "required": ["segments"],
            }
            with self.assertRaises(rs._UnsupportedBanSchemaBoundError):
                rs.build_tool_call_lark(
                    [{"type": "function", "function": {"name": "perform_reply", "parameters": params_large}}],
                    "required",
                    ban_phrases=["[cues"],
                    ban_fields=["reply"],
                    strict_ban_bounds=True,
                )
            self._compile_and_check(
                "perform_reply",
                params_large,
                ban=["[cues"],
                fields=["reply"],
                ok_samples=[
                    '<tool_call>\n<function=perform_reply>\n<parameter=segments>\n[{"reply": "[cued: ok"}]\n</parameter>\n</function>\n</tool_call>',
                    '<tool_call>\n<function=perform_reply>\n<parameter=segments>\n[{"reply": "[c] normal"}]\n</parameter>\n</function>\n</tool_call>',
                ],
                bad_samples=[
                    '<tool_call>\n<function=perform_reply>\n<parameter=segments>\n[{"reply": "[cues:happy]"}]\n</parameter>\n</function>\n</tool_call>',
                    '<tool_call>\n<function=perform_reply>\n<parameter=segments>\n[{"reply": ""}]\n</parameter>\n</function>\n</tool_call>',
                ],
                strict_ban_bounds=False,
            )

        # Invalid minLength > maxLength or negative/bool bounds must raise ValueError
        for bad_s in (
            {"type": "string", "minLength": 5, "maxLength": 2},
            {"type": "string", "minLength": -1},
            {"type": "string", "maxLength": True},
        ):
            with self.subTest(bad_s=bad_s):
                with self.assertRaises(ValueError):
                    rs.build_json_schema_ban_lark(
                        {"type": "object", "properties": {"reply": bad_s}, "required": ["reply"]},
                        ["[cues"],
                        ["reply"],
                    )

        # 2. Standalone response_format: json_schema + ban
        schema = {
            "type": "object",
            "properties": {
                "reply": {"type": "string"},
                "mood": {"type": "string"},
            },
            "required": ["reply", "mood"],
        }
        lark = rs.build_json_schema_ban_lark(schema, ["[cues"], ["reply"])
        self.assertIsNotNone(lark)
        ir = llguidance.LLMatcher.grammar_from_lark(lark)

        def acc_js(txt: str) -> bool:
            m = llguidance.LLMatcher(self.btok, ir)
            for b in txt.encode("utf-8"):
                if not m.consume_token(b):
                    return False
            return m.is_accepting()

        self.assertTrue(acc_js('{"reply": "clean", "mood": "[cues allowed here"}'))
        self.assertFalse(acc_js('{"reply": "[cues:bad", "mood": "ok"}'))

        # 3. tool_choice="auto" with ban enforces ban on both plain text and target tool fields
        tools = [{
            "type": "function",
            "function": {
                "name": "speak",
                "parameters": {
                    "type": "object",
                    "properties": {"reply": {"type": "string"}, "mood": {"type": "string"}},
                    "required": ["reply"],
                },
            },
        }]
        lark_auto = rs.build_tool_call_lark(tools, "auto", ban_phrases=["[cues"], ban_fields=["reply"], apply_to_plain_text=True)
        ir_auto = llguidance.LLMatcher.grammar_from_lark(lark_auto)

        def acc_auto(txt: str) -> bool:
            m = llguidance.LLMatcher(self.btok, ir_auto)
            for b in txt.encode("utf-8"):
                if not m.consume_token(b):
                    return False
            return m.is_accepting()

        self.assertTrue(acc_auto("Normal plain answer."))
        self.assertFalse(acc_auto("Bad [cues plain answer."))
        self.assertTrue(acc_auto("<tool_call>\n<function=speak>\n<parameter=reply>\nhello\n</parameter>\n<parameter=mood>\n[cues ok\n</parameter>\n</function>\n</tool_call>"))
        self.assertFalse(acc_auto("<tool_call>\n<function=speak>\n<parameter=reply>\n[cues bad\n</parameter>\n</function>\n</tool_call>"))

    def test_coerce_param_value_unwraps_ref_and_anyof_nullable(self) -> None:
        params_schema = {
            "type": "object",
            "$defs": {"MyInt": {"type": "integer"}, "MyObj": {"type": "object", "properties": {"k": {"type": "string"}}}},
            "properties": {
                "opt_int": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "opt_int_null": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "ref_int": {"$ref": "#/$defs/MyInt"},
                "opt_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "ref_obj": {"$ref": "#/$defs/MyObj"},
            },
        }
        tc = rs._parse_single_tool_call_inner(
            "<function=f>\n"
            "<parameter=opt_int>\n5\n</parameter>\n"
            "<parameter=opt_int_null>\nnull\n</parameter>\n"
            "<parameter=ref_int>\n42\n</parameter>\n"
            "<parameter=opt_str>\ntrue\n</parameter>\n"
            '<parameter=ref_obj>\n{"k": "v"}\n</parameter>\n'
            "</function>",
            {"f": params_schema},
        )
        self.assertIsNotNone(tc)
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args["opt_int"], 5)
        self.assertIs(type(args["opt_int"]), int)
        self.assertIsNone(args["opt_int_null"])
        self.assertEqual(args["ref_int"], 42)
        self.assertIs(type(args["ref_int"]), int)
        self.assertEqual(args["opt_str"], "true")
        self.assertIs(type(args["opt_str"]), str)
        self.assertEqual(args["ref_obj"], {"k": "v"})


class TestPhraseRedirectorStateMachine(unittest.TestCase):
    def test_string_param_starting_with_bracket_not_misparsed_as_json(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "speak",
                "parameters": {
                    "type": "object",
                    "properties": {"reply": {"type": "string"}, "mood": {"type": "string"}},
                    "required": ["reply"],
                },
            },
        }]
        modes = rs._build_tool_param_modes(tools)
        self.assertEqual(modes[("speak", "reply")], "raw")
        r = rs._PhraseRedirector({"哈哈哈": "[laughs]"}, ["reply"], tools_active=True, param_modes=modes)
        r.advance_text("<tool_call>\n<function=speak>\n<parameter=reply>\n")
        spans = r.advance_text("[laughs] 哈哈哈\n</parameter>\n")
        self.assertEqual(len(spans), 1)
        self.assertEqual("[laughs] 哈哈哈\n</parameter>\n"[spans[0][0] : spans[0][1]], "[laughs] 哈哈哈\n")
        self.assertFalse(spans[0][2])

    def test_unclosed_bracket_in_untyped_param_recovers_on_close_tag(self) -> None:
        r = rs._PhraseRedirector({"哈哈哈": "[laughs]"}, ["reply"], tools_active=True)
        r.advance_text("<tool_call>\n<function=speak>\n<parameter=note>\n[unclosed tag\n</parameter>\n<parameter=reply>\n")
        self.assertEqual(r.active_xml_param, "reply")
        spans = r.advance_text("哈哈哈\n</parameter>\n")
        self.assertTrue(len(spans) == 1)

    def test_auto_mode_plain_text_and_tool_call_isolation(self) -> None:
        r = rs._PhraseRedirector(
            {"哈哈哈": "[laughs]"},
            ["reply"],
            tools_active=True,
            apply_to_plain_text=True,
            allow_plain_outside_tool_call=True,
        )
        sp_plain = r.advance_text("哈哈哈，早安！")
        self.assertEqual(sp_plain, [(0, len("哈哈哈，早安！"), False)])
        sp_tc = r.advance_text("<tool_call>\n<function=f>\n<parameter=expr>\n哈哈哈\n</parameter>\n</tool_call>")
        self.assertEqual(sp_tc, [])

    def test_utf8_lead_byte_filter_blocks_false_holds(self) -> None:
        r = rs._PhraseRedirector({"嗚嗚嗚": "[sighs]", "嘆了口氣": "[sighs]"}, ["reply"], tools_active=False)
        wu_bytes = "嗚".encode("utf-8")
        cat_bytes = "貓".encode("utf-8")
        self.assertIn(wu_bytes[:2], r.lead_utf8_prefixes)
        self.assertNotIn(cat_bytes[:2], r.lead_utf8_prefixes)

    def test_replace_all_in_span_multi_match_and_budget(self) -> None:
        r = rs._PhraseRedirector({"哈哈哈": "[laughs]", "哈哈哈哈": "[laughs]", "呵呵呵": "[chuckles]"}, [], tools_active=False)
        out, cnt, lsrc, ltgt, after = r.replace_all_in_span("哈哈哈，呵呵呵，哈哈哈哈！", in_json=False, max_count=10)
        self.assertEqual(out, "[laughs]，[chuckles]，[laughs]！")
        self.assertEqual(cnt, 3)
        self.assertEqual((lsrc, ltgt, after), ("哈哈哈哈", "[laughs]", "！"))

        # Budget cap of 1 stops after first replacement
        out1, cnt1, _, _, _ = r.replace_all_in_span("哈哈哈，呵呵呵", in_json=False, max_count=1)
        self.assertEqual(out1, "[laughs]，呵呵呵")
        self.assertEqual(cnt1, 1)

    def test_inspect_text_holds_extendable_trailing_match_and_partial_prefix(self) -> None:
        r = rs._PhraseRedirector({"咳咳": "[coughs]", "咳咳咳": "[coughs]", "哈哈哈": "[laughs]"}, [], tools_active=False)
        # Trailing "咳咳" could still become "咳咳咳" -> MUST hold when allow_longer_hold=True!
        self.assertEqual(r.inspect_text("咳咳，咳咳", allow_longer_hold=True)[0], "HOLD")
        self.assertEqual(r.inspect_text("咳咳，咳咳咳", allow_longer_hold=True)[0], "MATCH")
        # Trailing "哈哈" after "哈哈哈，" could become second "哈哈哈" -> MUST hold!
        self.assertEqual(r.inspect_text("哈哈哈，哈哈", allow_longer_hold=True)[0], "HOLD")
        self.assertEqual(r.inspect_text("哈哈哈，哈哈哈", allow_longer_hold=True)[0], "MATCH")
        self.assertEqual(r.inspect_text("哈哈哈，哈囉", allow_longer_hold=True)[0], "MATCH")
        # When allow_longer_hold=False (EOF/budget), commits immediately
        self.assertEqual(r.inspect_text("咳咳，咳咳", allow_longer_hold=False)[0], "MATCH")

    def test_split_closing_xml_tag_cross_trims_previous_chunk(self) -> None:
        r = rs._PhraseRedirector({"哈哈哈": "[laughs]"}, ["reply"], tools_active=True, param_modes={("f", "reply"): "raw"})
        r.advance_text("<tool_call>\n<function=f>\n<parameter=reply>\n")
        sp1 = r.advance_text("哈哈哈\n</")
        self.assertEqual(sp1, [(0, 6, False)])
        sp2 = r.advance_text("parameter>\n")
        self.assertEqual(sp2, [])
        self.assertEqual(r.last_cross_trim, 2)
        self.assertIsNone(r.active_xml_param)

    def test_root_json_mode_scopes_fields_and_escapes(self) -> None:
        r = rs._PhraseRedirector({"哈哈哈": "[laughs]"}, ["reply"], tools_active=False, root_json_mode=True)
        txt = '{"mood": "哈哈哈", "reply": "哈哈哈！"}'
        spans = r.advance_text(txt)
        self.assertEqual(len(spans), 1)
        s, e, is_js = spans[0]
        self.assertEqual(txt[s:e], "哈哈哈！")
        self.assertTrue(is_js)


class _DummyProc:
    def __init__(self, rc: Optional[int] = None) -> None:
        self._rc = rc

    def poll(self) -> Optional[int]:
        return self._rc


class _DummyDaemon:
    def __init__(self, rc: Optional[int] = None) -> None:
        self.proc = _DummyProc(rc)
        self.lock = threading.Lock()
        self.has_mtp = False
        self.mtp_k = 1
        self.use_fr_spec = False
        self.has_trunk_k3 = True
        self.has_full_kv_ckpt = True
        self.kv_mode = "q8_0"
        self.pp_mode = "auto"
        self.max_ctx_toks = 4096
        self.n_vocab = 248320
        self.eos_id = 248046
        self.eot_id = 248044
        self.prefill_calls = 0

    def cmd_reset(self, clear_ckpts: bool = True) -> None:
        pass

    def cmd_prefill(self, *args: Any, **kwargs: Any) -> float:
        self.prefill_calls += 1
        return 0.1


class _DummyTok:
    def __init__(self) -> None:
        self.special = {}
        self.eos_id = 248046
        self.eot_id = 248044
        self.id2tok = []
        self.u2b = {}

    def encode(self, text: str) -> List[int]:
        return [1] * max(1, len(text) // 4)


class TestAPIHealthHotReloadAndCancel(unittest.TestCase):
    def _make_stub_engine(self, rules_path: Optional[Path] = None, daemon_rc: Optional[int] = None) -> rs.RDNAInferenceEngine:
        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _DummyDaemon(rc=daemon_rc)
        eng.model_id = "stub-model"
        eng.tok = _DummyTok()
        eng.special_set = set()
        eng.tool_call_start_id = None
        eng.tool_call_end_id = None
        eng.think_start_id = None
        eng.think_end_id = None
        eng.id_to_bytes = []
        eng.default_stop_ids = {248046, 248044}
        eng._grammar_cache_lock = threading.Lock()
        eng._grammar_cache = rs.collections.OrderedDict()
        eng._phrase_rules_lock = threading.Lock()
        eng._phrase_rules_path = rules_path
        eng._phrase_rules_sig = None
        eng._phrase_rules_fail_sig = None
        eng._phrase_rules_last_error = None
        eng._phrase_rules = rs.normalize_phrase_rules(None)
        eng._phrase_anti_echo_cache = rs.collections.OrderedDict()
        eng._lead_char_to_tids = {}
        eng._fr_profiles = {}
        eng._active_draft_tiles_sig = None
        if rules_path is not None:
            eng._reload_phrase_rules_if_changed(force=True)
        return eng

    def test_health_returns_503_when_daemon_exited(self) -> None:
        eng = self._make_stub_engine(daemon_rc=1)
        client = TestClient(rs.create_app(eng))
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["detail"], "daemon_exited")
        self.assertEqual(resp.json()["returncode"], 1)

    def test_cpu_embd_health_and_v1_embeddings_contract(self) -> None:
        # 1. Without embed_engine: /health reports cpu_embd + embedding disabled; /v1/embeddings returns 503
        eng = self._make_stub_engine()
        eng.daemon.has_cpu_embd = True
        c_no_emb = TestClient(rs.create_app(eng))
        h = c_no_emb.get("/health").json()
        self.assertTrue(h["cpu_embd"])
        self.assertFalse(h["embedding"]["enabled"])
        self.assertEqual(len(c_no_emb.get("/v1/models").json()["data"]), 1)
        self.assertEqual(c_no_emb.post("/v1/embeddings", json={"input": "hello"}).status_code, 503)
        self.assertEqual(c_no_emb.post("/v1/embeddings/prefixes", json={"prefixes": ["p"]}).status_code, 503)

        # 2. With stub CPU embed_engine: full OpenAI contract + validation boundaries
        class _StubCpuEmbed:
            remb_path = Path("Qwen3-Embedding-0.6B-INT8.remb")
            def __init__(self) -> None:
                self.prefixes: List[str] = []
                self.fail = False
            def info(self) -> Dict[str, Any]:
                return {"d_model": 4, "isa": "AVX-512-VNNI", "threads": 8, "prefix_slots": len(self.prefixes)}
            def register_prefix(self, p: str) -> int:
                self.prefixes.append(p)
                return len(self.prefixes) - 1
            def _encode_one(self, t: str) -> List[int]:
                return [1] * (len(t) + 1)
            def embed_batch(self, texts: List[str]) -> List[List[float]]:
                if self.fail:
                    raise RuntimeError("daemon crashed")
                return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

        stub_emb = _StubCpuEmbed()
        c = TestClient(rs.create_app(eng, embed_engine=stub_emb, embed_model_id="Qwen3-Embedding-0.6B-CPU"))
        h2 = c.get("/health").json()
        self.assertTrue(h2["embedding"]["enabled"])
        self.assertEqual(h2["embedding"]["device"], "cpu")
        self.assertEqual(h2["embedding"]["isa"], "AVX-512-VNNI")
        model_ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
        self.assertEqual(model_ids, ["stub-model", "Qwen3-Embedding-0.6B-CPU"])

        r1 = c.post("/v1/embeddings", json={"input": "hello"})
        self.assertEqual(r1.status_code, 200)
        j1 = r1.json()
        self.assertEqual(j1["object"], "list")
        self.assertEqual(len(j1["data"]), 1)
        self.assertEqual(j1["data"][0]["embedding"], [0.5, 0.5, 0.5, 0.5])
        self.assertEqual(j1["usage"]["prompt_tokens"], 6)

        r2 = c.post("/v1/embeddings", json={"input": ["a", "bc"]})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual([d["index"] for d in r2.json()["data"]], [0, 1])

        rp = c.post("/v1/embeddings/prefixes", json={"prefixes": ["Instruct: test\nQuery: "]})
        self.assertEqual(rp.status_code, 200)
        self.assertEqual(rp.json()["registered"], 1)

        for bad in (
            {"input": ""},
            {"input": []},
            {"input": [123]},
            {"input": ["ok", ""]},
            {"input": "ok", "encoding_format": "base64"},
        ):
            self.assertEqual(c.post("/v1/embeddings", json=bad).status_code, 400, f"Expected 400 for {bad}")
        self.assertEqual(c.post("/v1/embeddings/prefixes", json={"prefixes": [""]}).status_code, 400)

        stub_emb.fail = True
        self.assertEqual(c.post("/v1/embeddings", json={"input": "boom"}).status_code, 503)

    def test_grammar_matcher_error_never_returns_stop(self) -> None:
        eng = self._make_stub_engine()

        def _err_gen(**kwargs):
            yield {"type": "delta", "text": '<tool_call>\n<function=perform_reply>\n<parameter=segments>\n[{"reply": "[c'}
            raise rs.GrammarMatcherError("Grammar matcher error (LexerTooComplex)")

        eng.compile_grammar = lambda *a, **kw: None  # type: ignore[method-assign]
        eng.generate_stream = _err_gen  # type: ignore[method-assign]
        c = TestClient(rs.create_app(eng))
        tools = [{
            "type": "function",
            "function": {
                "name": "perform_reply",
                "parameters": {"type": "object", "properties": {"segments": {"type": "array"}}, "required": ["segments"]},
            },
        }]
        req_body = {
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": "required",
        }
        # 1. Non-streaming must return HTTP 500 grammar_error (NEVER HTTP 200 finish_reason='stop' with partial XML!)
        r_sync = c.post("/v1/chat/completions", json={**req_body, "stream": False})
        self.assertEqual(r_sync.status_code, 500)
        j_sync = r_sync.json()
        self.assertEqual(j_sync["error"]["type"], "grammar_error")
        self.assertIn("LexerTooComplex", j_sync["error"]["message"])
        self.assertNotIn("<tool_call>", j_sync["error"]["message"])

        # 2. SSE streaming must emit explicit error frame and NEVER emit finish_reason='stop' or dump partial XML!
        r_sse = c.post("/v1/chat/completions", json={**req_body, "stream": True})
        self.assertEqual(r_sse.status_code, 200)
        body = r_sse.text
        self.assertIn('"error"', body)
        self.assertIn("LexerTooComplex", body)
        self.assertNotIn('"finish_reason": "stop"', body)
        self.assertNotIn("<tool_call>", body)

    def test_put_phrase_rules_atomic_save_and_hot_reload_and_error_handling(self) -> None:
        # 1. Without --phrase-rules, save=True must return 400 (no silent no-op!)
        eng0 = self._make_stub_engine(rules_path=None)
        c0 = TestClient(rs.create_app(eng0))
        r_nosave = c0.put("/v1/phrase-rules", json={"enabled": True, "ban": ["x"], "save": True})
        self.assertEqual(r_nosave.status_code, 400)
        r_bad_save_type = c0.put("/v1/phrase-rules", json={"enabled": True, "ban": ["x"], "save": "yes"})
        self.assertEqual(r_bad_save_type.status_code, 400)

        # 2. With --phrase-rules file: atomic save, invalid JSON keeps previous rules + exposes last_error, delete resets
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "rules.json"
            eng = self._make_stub_engine(rules_path=p)
            c = TestClient(rs.create_app(eng))
            r_ok = c.put("/v1/phrase-rules", json={
                "enabled": True, "ban": ["[cues"], "replace": {"哈哈哈": "[laughs]"}, "fields": ["reply"], "save": True
            })
            self.assertEqual(r_ok.status_code, 200)
            self.assertTrue(p.exists())
            saved = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(saved["ban"], ["[cues"])
            self.assertEqual(saved["replace"], {"哈哈哈": "[laughs]"})

            # Write broken JSON -> keeps previous good rules + reports last_error in /health
            p.write_text("{broken json", encoding="utf-8")
            got = c.get("/v1/phrase-rules").json()
            self.assertTrue(got["enabled"])
            self.assertEqual(got["ban"], ["[cues"])
            h = c.get("/health").json()
            self.assertIn("JSONDecodeError", h["phrase_rules"].get("last_error", ""))

            # Delete file -> resets cleanly to disabled
            p.unlink()
            got2 = c.get("/v1/phrase-rules").json()
            self.assertFalse(got2["enabled"])
            self.assertEqual(got2["ban"], [])

    def test_pre_cancelled_request_never_prefills(self) -> None:
        eng = self._make_stub_engine()
        ev = threading.Event()
        ev.set()
        items = list(eng.generate_stream("hello world", cancel_ev=ev))
        self.assertEqual(items, [])
        self.assertEqual(eng.daemon.prefill_calls, 0)

    def test_invalid_messages_and_response_format_return_400(self) -> None:
        eng = self._make_stub_engine()
        c = TestClient(rs.create_app(eng))
        for body in [
            {"messages": ["not-an-object"]},
            {"messages": [{"role": 123, "content": "hi"}]},
            {"messages": [{"role": "user\nbad", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}], "n": 1.5},
            {"messages": [{"role": "user", "content": "hi"}], "stream": "false"},
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": "false"},
            {"messages": [{"role": "user", "content": "hi"}], "use_mtp": "false"},
            {"messages": [{"role": "user", "content": "hi"}], "parallel_tool_calls": "false"},
            {"messages": [{"role": "user", "content": "hi"}], "grammar": 123},
            {"messages": [{"role": "user", "content": "hi"}], "response_format": "json_object"},
            {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "bogus"}},
            {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": None}},
            {"messages": [{"role": "user", "content": "hi"}], "tools": ["not-a-dict"]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": [{}]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "bad name"}}]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f", "parameters": "not-an-object"}}]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a>\n</function>": {"type": "string"}}}}}]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"bad name": {"type": "string"}}}}}]},
            {"messages": [{"role": "user", "content": "hi"}], "top_k": 3_000_000_000},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 1e40},
            {"messages": [{"role": "user", "content": "hi"}], "repeat_penalty": 1e40},
            {"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": 1e40},
            {"messages": [{"role": "user", "content": "hi"}], "presence_penalty": -1e40},
        ]:
            with self.subTest(body=body):
                r = c.post("/v1/chat/completions", json=body)
                self.assertEqual(r.status_code, 400, f"Expected 400, got {r.status_code}: {r.text}")

    def test_dead_daemon_and_mid_rpc_broken_pipe_return_503(self) -> None:
        # 1. Already exited daemon fails fast with 503 for BOTH non-streaming and streaming
        eng_dead = self._make_stub_engine(daemon_rc=1)
        c_dead = TestClient(rs.create_app(eng_dead), raise_server_exceptions=False)
        for is_st in (False, True):
            r = c_dead.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": is_st})
            self.assertEqual(r.status_code, 503, f"stream={is_st}: {r.status_code} {r.text}")
            self.assertEqual(r.json()["error"]["type"], "daemon_error")

        # 2. Alive at check time, then BrokenPipeError mid-RPC -> clean 503 JSON (NOT 500!)
        eng_crash = self._make_stub_engine(daemon_rc=None)
        eng_crash.daemon.active_tokens = []
        eng_crash.daemon.checkpoints = {}
        eng_crash.daemon._slot_lru = rs.collections.OrderedDict()

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise BrokenPipeError(32, "Broken pipe")

        eng_crash.daemon.cmd_reset = _boom  # type: ignore[method-assign]
        c_crash = TestClient(rs.create_app(eng_crash), raise_server_exceptions=False)
        r_crash = c_crash.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r_crash.status_code, 503, f"Expected 503 on mid-RPC BrokenPipeError, got {r_crash.status_code}: {r_crash.text}")
        self.assertEqual(r_crash.json()["error"]["type"], "daemon_error")

    def test_scratch_snapshot_failure_flushes_without_corrupting_gpu_pos(self) -> None:
        # Mock daemon where scratch snapshot fails while redir is holding "哈哈", followed by "哈"
        eng = self._make_stub_engine(daemon_rc=None)
        eng.tok.id2tok = ["", "哈哈", "哈", "<|im_end|>"]
        eng.tok.eos_id = 3
        eng.tok.eot_id = 3
        eng.default_stop_ids = {3}
        eng.id_to_bytes = [b"", "哈哈".encode("utf-8"), "哈".encode("utf-8"), b"<|im_end|>"]
        eng.special_set = {3}
        eng._gtok = lambda s: [1, 2]  # type: ignore[assignment]
        d = eng.daemon
        d.has_trunk_k3 = False
        d.active_tokens = []
        d.checkpoints = {}
        d._slot_lru = rs.collections.OrderedDict()
        d.prefill_positions: List[int] = []
        d.cmd_scratch_ckpt_save = lambda slot, pos: False  # type: ignore[attr-defined]
        d.cmd_scratch_ckpt_restore = lambda slot, pos: False  # type: ignore[attr-defined]
        d.cmd_scratch_ckpt_drop = lambda slot: None  # type: ignore[attr-defined]
        d.cmd_ckpt_save = lambda slot, toks: None  # type: ignore[attr-defined]
        d.cmd_sample_last = lambda *a, **kw: 1  # "哈哈" -> enters hold at save_pos=len(prompt)
        step_seq = iter([2, 3])  # "哈", then EOS
        d.cmd_step_k1 = lambda *a, **kw: next(step_seq)  # type: ignore[attr-defined]

        def _rec_prefill(pos0: int, toks: List[int], **kw: Any) -> float:
            d.prefill_positions.append(pos0)
            return 0.1

        d.cmd_prefill = _rec_prefill  # type: ignore[method-assign]
        evs = list(eng.generate_stream(
            "hello",
            phrase_rules=rs.normalize_phrase_rules({"enabled": True, "replace": {"哈哈哈": "[laughs]"}}),
        ))
        text = "".join(e["text"] for e in evs if e["type"] == "delta")
        # Snapshot failed -> flushed "哈哈" safely before step_k1, then emitted "哈"; NO bogus rewind prefill!
        self.assertEqual(text, "哈哈哈")
        self.assertEqual(d.prefill_positions, [0])


class TestTokenizerConsistency(unittest.TestCase):
    def test_cached_bpe_matches_roundtrip_on_9b_gguf(self) -> None:
        m9 = KIT_DIR / "models_9b" / "Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf"
        if not m9.exists():
            self.skipTest("9B GGUF not present")
        tok = Qwen35GGUFTokenizer(m9)
        sample = (
            "<|im_start|>system\n你是桌面夥伴。<|im_end|>\n"
            "<|im_start|>user\n哈哈哈！Test JSON {\"reply\": \"嗚嗚嗚，你好！\"} 12345<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n</tool_call>"
        )
        ids1 = tok.encode(sample)
        ids2 = tok.encode(sample)
        self.assertEqual(ids1, ids2)
        self.assertEqual(tok.decode(ids1), sample)

        # Concurrent multi-thread encode stress test (verifies thread-safe LRU BPE cache)
        def _worker(idx: int) -> List[int]:
            return tok.encode(f"{sample} worker_{idx}_測試")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_worker, range(64)))
        for idx, ids in enumerate(results):
            self.assertEqual(tok.decode(ids), f"{sample} worker_{idx}_測試")


class TestPortabilityAndHygiene(unittest.TestCase):
    def test_no_hardcoded_local_paths_in_deliverables(self) -> None:
        deliverables = [
            "rdna_server.py",
            "smoke_chat_27b.py",
            "start_rdna_server.ps1",
            "check_engine_health.py",
            "test_rdna_server.py",
        ]
        # Match Windows drive paths (e.g. C:\..., D:/..., excluding regex/URLs) and personal/local machine markers
        drive_re = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")
        forbidden_re = re.compile(
            r"AiTable-v0\.2|Qwen35-08B-QuantLab|aitable-train-rocm|_rocm_sdk_devel|"
            r"Development[\\/]+NativeBuild|[\\/]Users[\\/][A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+",
            re.IGNORECASE,
        )
        for name in deliverables:
            p = KIT_DIR / name
            self.assertTrue(p.is_file(), f"Missing deliverable: {name}")
            text = p.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                with self.subTest(file=name, line=lineno):
                    self.assertIsNone(
                        forbidden_re.search(line),
                        f"Hardcoded local/personal path marker in {name}:{lineno}: {line.strip()}",
                    )
                    self.assertIsNone(
                        drive_re.search(line),
                        f"Hardcoded drive path in {name}:{lineno}: {line.strip()}",
                    )

        # Self-check the guard regex catches tricky drive paths (e.g. \n, \t, \r, forward slash) and POSIX home paths
        for sample in (r"C:\AiTable-v0.2\Runtimes", r"C:\temp\foo", r"D:\new\bar", "E:/rocm/bin"):
            self.assertIsNotNone(drive_re.search(sample), f"Guard regex failed to catch {sample!r}")
        for sample in ("/Users/dev/project", "/home/alice/rocm", r"\Users\alice\kit"):
            self.assertIsNotNone(forbidden_re.search(sample), f"Forbidden regex failed to catch {sample!r}")

    def test_discover_rocm_dirs_portable_and_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "AiTableProj"
            mod_dir = proj / "Modules" / "RDNA_HIP"
            exe_dir = proj / "Runtimes" / "rdna_hip"
            fpx_dir = proj / "Runtimes" / "llama.cpp" / "FPX_CHECKPOINT"
            explicit_dir = root / "explicit_rocm"
            env_rocm_bin = root / "env_rocm_bin"
            aitable_env_root = root / "env_aitable"
            aitable_env_fpx = aitable_env_root / "Runtimes" / "llama.cpp" / "FPX_CHECKPOINT"
            rocm_root = root / "rocm_sdk"
            rocm_bin = rocm_root / "bin"
            hip_root = root / "hip_sdk"
            hip_bin = hip_root / "bin"
            isolated_dir = root / "standalone_only"

            for d in (
                mod_dir, exe_dir, fpx_dir, explicit_dir, env_rocm_bin,
                aitable_env_fpx, rocm_bin, hip_bin, isolated_dir,
            ):
                d.mkdir(parents=True, exist_ok=True)
            # Even if exe_dir has amdhip64_7.dll alone, AITABLE_ROOT must still be discovered for rocblas/libhipblaslt
            (exe_dir / "amdhip64_7.dll").write_bytes(b"")

            exe_proj = exe_dir / "rdna9070.exe"
            exe_iso = isolated_dir / "rdna9070.exe"

            for mod_name, mod_obj, fn in (
                ("rdna_server", rs, rs._discover_rocm_dirs),
                ("check_engine_health", ceh, ceh._discover_rocm_dirs),
            ):
                with self.subTest(module=mod_name):
                    # Isolate KIT_DIR so test stays deterministic even if run inside an AiTable checkout!
                    with mock.patch.object(mod_obj, "KIT_DIR", isolated_dir):
                        # 1. Completely isolated standalone dir + clean env -> ONLY exe.parent (zero leaked local paths!)
                        with mock.patch.dict(os.environ, {}, clear=True):
                            dirs_iso = fn(exe_iso, None)
                        self.assertEqual([p.resolve() for p in dirs_iso], [isolated_dir.resolve()])

                        # 2. Project layout with clean env -> auto-discovers co-located Runtimes/rdna_hip + sibling FPX_CHECKPOINT
                        with mock.patch.dict(os.environ, {}, clear=True):
                            dirs_proj = fn(exe_proj, None)
                        self.assertEqual(
                            [p.resolve() for p in dirs_proj],
                            [exe_dir.resolve(), fpx_dir.resolve()],
                        )

                        # 3. Full priority order + deduplication + ignoring nonexistent paths
                        env_map = {
                            "RDNA_ROCM_BIN": f'"{env_rocm_bin}"{os.pathsep}{root / "does_not_exist"}{os.pathsep}{root}{os.sep}bad|path',
                            "AITABLE_ROOT": f'"{aitable_env_root}"',
                            "ROCM_PATH": str(rocm_root),
                            "HIP_PATH": str(hip_root),
                        }
                        with mock.patch.dict(os.environ, env_map, clear=True):
                            dirs_full = fn(exe_proj, [f"{explicit_dir}{os.pathsep}{explicit_dir}"])
                        resolved = [p.resolve() for p in dirs_full]
                        expected_prefix = [
                            explicit_dir.resolve(),
                            env_rocm_bin.resolve(),
                            exe_dir.resolve(),
                            fpx_dir.resolve(),
                            aitable_env_fpx.resolve(),
                            rocm_bin.resolve(),
                            rocm_root.resolve(),
                            hip_bin.resolve(),
                            hip_root.resolve(),
                        ]
                        self.assertEqual(resolved, expected_prefix)

                        # 4. Relative path deduplication (explicit '.' matching exe_dir must NOT create duplicates)
                        old_cwd = os.getcwd()
                        try:
                            os.chdir(isolated_dir)
                            with mock.patch.dict(os.environ, {}, clear=True):
                                dirs_rel = fn(exe_iso, ["."])
                            self.assertEqual(dirs_rel, [isolated_dir.resolve()])
                        finally:
                            os.chdir(old_cwd)

                    # 5. KIT_DIR inside Modules/RDNA_HIP discovers project Runtimes even with external exe_iso
                    with mock.patch.object(mod_obj, "KIT_DIR", mod_dir):
                        with mock.patch.dict(os.environ, {}, clear=True):
                            dirs_mod = fn(exe_iso, None)
                        self.assertEqual(
                            [p.resolve() for p in dirs_mod],
                            [isolated_dir.resolve(), exe_dir.resolve(), fpx_dir.resolve()],
                        )

            # 6. _rocm_env sets Tensile libpaths from discovered dirs (incl. empty env override) without clobbering non-empty overrides
            rb_lib = fpx_dir / "rocblas" / "library"
            lt_gfx = fpx_dir / "hipblaslt" / "library" / "gfx1201"
            rb_lib.mkdir(parents=True, exist_ok=True)
            lt_gfx.mkdir(parents=True, exist_ok=True)
            with mock.patch.object(ceh, "KIT_DIR", isolated_dir):
                with mock.patch.dict(os.environ, {"PATH": "", "ROCBLAS_TENSILE_LIBPATH": "", "HIPBLASLT_TENSILE_LIBPATH": ""}, clear=True):
                    env_out = ceh._rocm_env(exe_proj, None)
                self.assertEqual(Path(env_out["ROCBLAS_TENSILE_LIBPATH"]).resolve(), rb_lib.resolve())
                self.assertEqual(Path(env_out["HIPBLASLT_TENSILE_LIBPATH"]).resolve(), lt_gfx.resolve())

                with mock.patch.dict(os.environ, {"PATH": "", "ROCBLAS_TENSILE_LIBPATH": "custom_rb", "HIPBLASLT_TENSILE_LIBPATH": "custom_lt"}, clear=True):
                    env_keep = ceh._rocm_env(exe_proj, None)
                self.assertEqual(env_keep["ROCBLAS_TENSILE_LIBPATH"], "custom_rb")
                self.assertEqual(env_keep["HIPBLASLT_TENSILE_LIBPATH"], "custom_lt")

    def test_dll_not_found_diagnostics(self) -> None:
        self.assertIn("STATUS_DLL_NOT_FOUND", ceh._dll_hint(3221225781))
        self.assertIn("STATUS_DLL_NOT_FOUND", ceh._dll_hint(-1073741515))
        self.assertEqual(ceh._dll_hint(0), "")

        # 1. Verify RDNADaemonClient._read_exact surfaces STATUS_DLL_NOT_FOUND hint on rc=0xC0000135
        client = object.__new__(rs.RDNADaemonClient)
        client.proc = _DummyProc(rc=3221225781)  # type: ignore[assignment]

        class _EOFStream:
            def read(self, _n: int) -> bytes:
                return b""

        client._out = _EOFStream()  # type: ignore[assignment]
        with self.assertRaises(RuntimeError) as ctx:
            client._read_exact(8)
        self.assertIn("STATUS_DLL_NOT_FOUND", str(ctx.exception))
        self.assertIn("libhipblaslt.dll", str(ctx.exception))

        # 2. Verify RDNADaemonClient._rpc BrokenPipeError path ALSO waits & surfaces STATUS_DLL_NOT_FOUND hint
        class _WaitProc:
            def poll(self) -> Optional[int]:
                return None

            def wait(self, timeout: Optional[float] = None) -> int:
                return 3221225781

        class _BrokenInStream:
            def write(self, _b: bytes) -> int:
                raise BrokenPipeError(32, "Broken pipe")

            def flush(self) -> None:
                pass

        client2 = object.__new__(rs.RDNADaemonClient)
        client2.proc = _WaitProc()  # type: ignore[assignment]
        client2._in = _BrokenInStream()  # type: ignore[assignment]
        with self.assertRaises(RuntimeError) as ctx2:
            client2._rpc(rs.D_CMD_INFO)
        self.assertIn("rc=3221225781", str(ctx2.exception))
        self.assertIn("STATUS_DLL_NOT_FOUND", str(ctx2.exception))
        self.assertIn("libhipblaslt.dll", str(ctx2.exception))

    def test_check_engine_health_cli_fail_fast_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_exe = root / "rdna9070.exe"
            fake_model = root / "model.gguf"
            fake_exe.write_bytes(b"")
            fake_model.write_bytes(b"")

            # 1. --skip-unit without --model must fail (never fake ALL PASS!)
            with mock.patch.object(sys, "argv", ["check_engine_health.py", "--exe", str(fake_exe), "--skip-unit"]):
                self.assertEqual(ceh.main(), 1)

            # 2. --bf16-ref without --model/--prompts-json must fail (never silently skip!)
            with mock.patch.object(sys, "argv", ["check_engine_health.py", "--exe", str(fake_exe), "--bf16-ref", "ref.npz"]):
                self.assertEqual(ceh.main(), 1)
            with mock.patch.object(sys, "argv", ["check_engine_health.py", "--exe", str(fake_exe), "--model", str(fake_model), "--bf16-ref", "ref.npz"]):
                self.assertEqual(ceh.main(), 1)

            # 3. Missing --exe or --model returns rc=1 cleanly (no FileNotFoundError traceback)
            with mock.patch.object(sys, "argv", ["check_engine_health.py", "--exe", str(root / "missing.exe")]):
                self.assertEqual(ceh.main(), 1)
            with mock.patch.object(sys, "argv", ["check_engine_health.py", "--exe", str(fake_exe), "--skip-unit", "--model", str(root / "missing.gguf")]):
                self.assertEqual(ceh.main(), 1)

            # 4. --model without numpy fails fast BEFORE running any GPU subprocess!
            with mock.patch.object(ceh, "np", None):
                with mock.patch.object(ceh.subprocess, "run") as m_run:
                    with mock.patch.object(sys, "argv", ["check_engine_health.py", "--exe", str(fake_exe), "--model", str(fake_model)]):
                        self.assertEqual(ceh.main(), 1)
                    m_run.assert_not_called()


class TestIncrementalNgramAndMatcherCache(unittest.TestCase):
    def test_b6_incremental_ngram_matches_full_rebuild_across_forks_and_rollbacks(self) -> None:
        import random

        rng = random.Random(20261201)
        inc = rs.IncrementalNgramIndex(max_scan_cands=12)

        def build_fresh(seq: List[int], cur: Optional[int]) -> rs.IncrementalNgramIndex:
            ref = rs.IncrementalNgramIndex(max_scan_cands=12)
            for t in seq:
                ref.push(t)
            if cur is not None:
                ref.push(cur)
            return ref

        # Deliberately tiny vocab (6 tokens) so trigrams collide > 20 times (tests > max_scan_cands rollback!)
        committed: List[int] = [rng.randrange(6) for _ in range(120)]
        for step in range(180):
            op = step % 6
            if op in (0, 1, 2):
                committed.extend(rng.randrange(6) for _ in range(rng.randint(1, 3)))
            elif op == 3:
                keep = rng.randint(0, len(committed))
                committed = committed[:keep] + [rng.randrange(6) for _ in range(rng.randint(1, 20))]
            elif op == 4:
                keep = rng.randint(0, max(0, len(committed) - 1))
                committed = committed[:keep]

            cur_tok = rng.randrange(6)
            inc.sync(committed, cur_tok)
            ref = build_fresh(committed, cur_tok)

            self.assertEqual(inc.seq, ref.seq, f"seq diverged at step {step}")
            self.assertEqual(inc.ng3, ref.ng3, f"ng3 dict diverged at step {step}")
            self.assertEqual(inc.propose(), ref.propose(), f"propose() diverged at step {step}")
            for extra in range(6):
                self.assertEqual(
                    inc.propose(extra_tok=extra),
                    ref.propose(extra_tok=extra),
                    f"propose(extra={extra}) diverged at step {step}",
                )
        self.assertGreater(inc.total_reused, 1000, "Expected significant prefix reuse in IncrementalNgramIndex")
        self.assertGreater(inc.total_reused, inc.total_pushed)
        self.assertGreater(inc.total_truncated, 0)

    def test_b13_cached_llmatcher_matches_raw_across_rollback_ff_eos_and_errors(self) -> None:
        btok = llguidance.LLTokenizer("byte")
        schema = json.dumps({
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["ok", "retry"]},
                "reply": {"type": "string", "minLength": 1, "maxLength": 12},
            },
            "required": ["status", "reply"],
            "additionalProperties": False,
        })
        ir = llguidance.LLMatcher.grammar_from_json_schema(schema)
        raw = llguidance.LLMatcher(btok, ir)
        cached = rs._CachedLLMatcher(llguidance.LLMatcher(btok, ir), max_payload_entries=8)

        def assert_step_equal(label: str) -> bytes:
            self.assertEqual(cached.is_error(), raw.is_error(), f"is_error mismatch at {label}")
            self.assertEqual(cached.is_stopped(), raw.is_stopped(), f"is_stopped mismatch at {label}")
            self.assertEqual(cached.is_accepting(), raw.is_accepting(), f"is_accepting mismatch at {label}")
            ff_c = cached.compute_ff_tokens()
            ff_r = raw.compute_ff_tokens()
            self.assertEqual(ff_c, ff_r, f"ff_tokens mismatch at {label}")
            ff_c.append(999999)
            self.assertEqual(cached.compute_ff_tokens(), ff_r, f"ff_tokens cache corrupted at {label}")
            bm_c = cached.compute_bitmask()
            bm_r = raw.compute_bitmask()
            self.assertEqual(bm_c, bm_r, f"bitmask mismatch at {label}")
            return bm_c

        assert_step_equal("init-1")
        assert_step_equal("init-2-hit")

        sample_json = b'{"status":"ok","reply":"hi"}'
        for idx, tok in enumerate(sample_json):
            bm0 = assert_step_equal(f"pos{idx}-pre")
            self.assertTrue(rs._mask_allows(bm0, tok), f"Expected byte {tok!r} allowed at pos {idx}")

            if idx + 1 < len(sample_json):
                t1, t2 = sample_json[idx], sample_json[idx + 1]
                self.assertEqual(cached.consume_token(t1), raw.consume_token(t1))
                assert_step_equal(f"pos{idx}-probe1")
                self.assertEqual(cached.consume_token(t2), raw.consume_token(t2))
                assert_step_equal(f"pos{idx}-probe2")
                self.assertEqual(cached.rollback(2), raw.rollback(2))
                assert_step_equal(f"pos{idx}-post-rollback")

            self.assertEqual(cached.consume_token(tok), raw.consume_token(tok))

        assert_step_equal("terminal")
        self.assertTrue(cached.is_accepting())
        self.assertGreater(cached.bm_hits, 20)
        self.assertGreater(cached.ff_hits, 20)

        cached.reset()
        raw.reset()
        assert_step_equal("after-reset")

        self.assertEqual(cached.rollback(99), raw.rollback(99))
        self.assertTrue(cached.is_error())
        self.assertEqual(cached.is_error(), raw.is_error())


class TestMiniCPM5Integration(unittest.TestCase):
    def test_minicpm5_pretokenize_numbers_and_spaces(self) -> None:
        from smoke_chat_27b import minicpm5_pretokenize

        self.assertEqual(
            minicpm5_pretokenize("   123   4567   !@#   abc"),
            ["   ", "123", "   ", "456", "7", "  ", " !@#", "  ", " abc"],
        )
        self.assertEqual(
            minicpm5_pretokenize("2026年12月6日 RX 9070"),
            ["202", "6", "年", "12", "月", "6", "日", " RX", " ", "907", "0"],
        )

    def test_minicpm5_parse_and_stream_router_with_cdata_and_json(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "perform_reply",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "segments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"reply": {"type": "string"}, "emotion": {"type": "string"}},
                                "required": ["reply"],
                            },
                        },
                        "count": {"type": "integer"},
                        "note": {"type": "string"},
                    },
                    "required": ["segments"],
                },
            },
        }]
        raw = (
            'Before text <function name="perform_reply">'
            '<param name="segments"><![CDATA[[{"reply":"早安 <3 & 嗨","emotion":"happy"}]]]></param>'
            '<param name="count">3</param>'
            '<param name="note"><![CDATA[line1\n]]>]]><![CDATA[end]]></param>'
            "</function>"
        )
        # Note: standard escaped CDATA roundtrip via _format_minicpm5_param_value
        escaped = rs._format_minicpm5_param_value("a<b&c]]>d\ne")
        self.assertEqual(rs._strip_cdata(escaped), "a<b&c]]>d\ne")

        raw2 = (
            'Before text <function name="perform_reply">'
            '<param name="segments"><![CDATA[[{"reply":"早安 <3 & 嗨","emotion":"happy"}]]]></param>'
            '<param name="count">3</param>'
            f'<param name="note">{escaped}</param>'
            "</function>"
        )
        clean, calls = rs.parse_tool_calls(raw2, tools, xml_style="minicpm5")
        self.assertEqual(clean, "Before text")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "perform_reply")
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["segments"], [{"reply": "早安 <3 & 嗨", "emotion": "happy"}])
        self.assertEqual(args["count"], 3)
        self.assertEqual(args["note"], "a<b&c]]>d\ne")

        # Streaming router: feed 1 char at a time -> ZERO raw XML leak in content!
        router = rs.ToolCallStreamRouter(tools, xml_style="minicpm5")
        content_chunks: List[str] = []
        tc_events: List[Dict[str, Any]] = []
        for ch in raw2:
            for kind, payload in router.feed(ch):
                if kind == "content":
                    content_chunks.append(payload)
                else:
                    tc_events.append(payload)
        for kind, payload in router.finish():
            if kind == "content":
                content_chunks.append(payload)
            else:
                tc_events.append(payload)
        self.assertTrue(router.has_tool_calls)
        self.assertEqual("".join(content_chunks), "Before text ")
        self.assertNotIn("<function", "".join(content_chunks))
        self.assertNotIn("<param", "".join(content_chunks))
        self.assertEqual(len(tc_events), 2)
        self.assertEqual(tc_events[0]["function"]["name"], "perform_reply")
        self.assertEqual(json.loads(tc_events[1]["function"]["arguments"]), args)

    def test_minicpm5_lark_grammar_and_phrase_redirector_cdata_json(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "perform_reply",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "segments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"reply": {"type": "string"}, "emotion": {"type": "string"}},
                                "required": ["reply"],
                            },
                            "minItems": 1,
                        },
                        "note": {"type": "string"},
                    },
                    "required": ["segments"],
                },
            },
        }]
        # Byte-level tokenizer check (no special IDs -> literal "<function", "</function>", "<param", "</param>")
        lark = rs.build_tool_call_lark(
            tools=tools,
            tool_choice_mode="required",
            parallel_tool_calls=False,
            ban_phrases=["[cues"],
            ban_fields=["reply", "note"],
            xml_style="minicpm5",
        )
        btok = llguidance.LLTokenizer("byte")
        ir = llguidance.grammar_from("lark", lark)

        def _accepts(s: str) -> bool:
            m = llguidance.LLMatcher(btok, ir)
            if m.is_error():
                raise AssertionError(m.get_error())
            for b in s.encode("utf-8"):
                if not rs._mask_allows(m.compute_bitmask(), b):
                    return False
                if not m.consume_token(b):
                    return False
            return m.is_accepting()

        self.assertTrue(_accepts('<function name="perform_reply"><param name="segments">[{"reply":"你好"}]</param></function>'))
        self.assertTrue(_accepts('<function name="perform_reply"><param name="segments"><![CDATA[[{"reply":"你好"}]]]></param><param name="note"><![CDATA[a<b&c]]></param></function>'))
        # Banned phrase in nested JSON reply -> rejected
        self.assertFalse(_accepts('<function name="perform_reply"><param name="segments">[{"reply":"oops [cues"}]</param></function>'))
        # Banned phrase in sibling field emotion -> ALLOWED (field scoping!)
        self.assertTrue(_accepts('<function name="perform_reply"><param name="segments">[{"reply":"ok","emotion":"[cues"}]</param></function>'))
        # Duplicate second call when parallel_tool_calls=False -> rejected
        self.assertFalse(_accepts('<function name="perform_reply"><param name="segments">[{"reply":"a"}]</param></function><function name="perform_reply"><param name="segments">[{"reply":"b"}]</param></function>'))
        # Leading text before <function when required -> rejected
        self.assertFalse(_accepts('Hi <function name="perform_reply"><param name="segments">[{"reply":"a"}]</param></function>'))

        # _PhraseRedirector with CDATA-wrapped JSON array must NOT push bogus '[' frames!
        param_modes = rs._build_tool_param_modes(tools)
        redir = rs._PhraseRedirector(
            replace_map={"嗚嗚": "[sighs]"},
            fields=["segments[].reply", "note"],
            tools_active=True,
            param_modes=param_modes,
            xml_style="minicpm5",
        )
        sample_xml = '<function name="perform_reply"><param name="segments"><![CDATA[[{"emotion":"嗚嗚","reply":"嗚嗚"}]]]></param></function>'
        elig_chars: List[str] = []
        for ch in sample_xml:
            spans = redir.advance_text(ch)
            if spans:
                elig_chars.append(ch)
        self.assertEqual("".join(elig_chars), "嗚嗚")

    def test_minicpm5_chat_template_and_all_fa_ckpt_bytes(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
            },
        }]
        msgs = [
            {"role": "system", "content": "You are Mira."},
            {"role": "user", "content": "What time is it?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": '{"tz":"Asia/Taipei"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "12:00"},
            {"role": "user", "content": "Thanks!"},
        ]
        prompt, sys_end = rs.RDNAInferenceEngine.format_chat_messages(
            msgs, enable_thinking=False, tools=tools, tool_choice_mode="auto", xml_style="minicpm5"
        )
        self.assertTrue(prompt.startswith("<s><|im_start|>system\nYou are Mira.\n\n# Tools"))
        self.assertIn('<function name="get_time"><param name="tz">Asia/Taipei</param></function><|im_end|>\n', prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertTrue(prompt[:sys_end].endswith("<|im_end|>\n"))

        # All-FA checkpoint byte estimate (MiniCPM5: 28 FA layers, n_head_kv=2, gdn_snap_bytes=0)
        cli = object.__new__(rs.RDNADaemonClient)
        cli.n_layer = 28
        cli.n_embd = 2048
        cli.has_mtp = False
        cli.kv_mode_id = 0
        cli.gdn_snap_bytes = 0
        cli.n_head_kv = 2
        est = cli._est_ckpt_bytes(2048)
        # 28 layers * 128 pages * 16 toks * 2 kv_heads * 272 B + 8192 B = 31,203,328 B
        self.assertEqual(est, 28 * 128 * 16 * 2 * 272 + 2048 * 4)

    def test_minicpm5_cdata_embedded_closing_tags_and_auto_plain_angle_bracket(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "write_xml",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}, "note": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }]
        tricky = (
            'Use <function> syntax here: '
            '<function name="write_xml">'
            '<param name="code"><![CDATA[<a></param></function><b>]]></param>'
            '<param name="note">ok</param>'
            '</function>'
        )
        content, calls = rs.parse_minicpm5_tool_calls(tricky, tools)
        self.assertEqual(content, "Use <function> syntax here:")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "write_xml")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"code": "<a></param></function><b>", "note": "ok"},
        )

        # Char-by-char SSE router: plain "<function> syntax" must stream live BEFORE finish(),
        # and embedded </function> inside CDATA must NOT prematurely close the tool call!
        router = rs.ToolCallStreamRouter(tools, xml_style="minicpm5")
        seen_live_plain = False
        stream_content: List[str] = []
        stream_args: List[str] = []
        stream_name = ""
        for ch in tricky:
            for ev_type, payload in router.feed(ch):
                if ev_type == "content":
                    stream_content.append(payload)
                    if "<function> syntax" in "".join(stream_content):
                        seen_live_plain = True
                elif ev_type == "tool_call_delta":
                    fn = payload.get("function") or {}
                    if fn.get("name"):
                        stream_name += fn["name"]
                    if fn.get("arguments"):
                        stream_args.append(fn["arguments"])
        for ev_type, payload in router.finish():
            if ev_type == "content":
                stream_content.append(payload)
        self.assertTrue(seen_live_plain, "Plain '<function>' text should stream live without stalling SSE")
        self.assertEqual("".join(stream_content).strip(), "Use <function> syntax here:")
        self.assertEqual(stream_name, "write_xml")
        self.assertEqual(
            json.loads("".join(stream_args)),
            {"code": "<a></param></function><b>", "note": "ok"},
        )

    def test_cmd_info_60byte_moe_cpu_and_legacy_44byte_compat(self) -> None:
        import struct
        cli = object.__new__(rs.RDNADaemonClient)
        # Legacy 44-byte frame (pre-v2.18.0)
        legacy = struct.pack("<8iQI", 130560, 2048, 28, 1, 130073, 0, 0, 8192, 0, 1 | 2 | 4)
        cli._rpc = lambda op, payload=b"": legacy
        info_old = cli.cmd_info()
        self.assertFalse(info_old["has_cpu_moe"])
        self.assertFalse(info_old["moe_dynamic_cache"])
        self.assertEqual(info_old["moe_cpu_experts"], 0)
        self.assertEqual(info_old["moe_cpu_isa"], "")

        # Extended 60-byte frame (v2.18.0 with Hybrid CPU+GPU MoE + Dynamic Hot-Expert Cache bit6)
        ext = struct.pack("<8iQI4i", 130560, 2048, 28, 1, 130073, 0, 0, 8192, 0, 1 | 2 | 4 | 32 | 64, 80, 80, 8, 2)
        cli._rpc = lambda op, payload=b"": ext
        info_new = cli.cmd_info()
        self.assertTrue(info_new["has_cpu_moe"])
        self.assertTrue(info_new["moe_dynamic_cache"])
        self.assertEqual(info_new["moe_gpu_experts"], 80)
        self.assertEqual(info_new["moe_cpu_experts"], 80)
        self.assertEqual(info_new["moe_cpu_threads"], 8)
        self.assertEqual(info_new["moe_cpu_isa"], "AVX-512-VNNI")

    @unittest.skipUnless(sys.platform == "win32", "Win32 Job Object test is Windows-only")
    def test_win32_job_object_kills_orphan_child_on_parent_terminate(self) -> None:
        import ctypes
        import subprocess
        from ctypes import wintypes

        # Spawn a parent Python process that spawns a 60s sleeping child and binds it to a kill-on-close Job Object.
        # When we forcefully terminate the parent, the OS kernel MUST kill the child automatically (zero orphan!).
        parent_code = (
            "import subprocess, sys, time\n"
            f"sys.path.insert(0, {str(rs.KIT_DIR)!r})\n"
            "import rdna_server as rs\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "job = rs._attach_win32_kill_on_close_job(child.pid)\n"
            "assert job is not None, 'Job attach failed'\n"
            "print(child.pid, flush=True)\n"
            "time.sleep(60)\n"
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child_pid = None
        try:
            assert parent.stdout is not None
            line = parent.stdout.readline().strip()
            self.assertTrue(line.isdigit(), f"Unexpected parent stdout={line!r}")
            child_pid = int(line)

            # Force-terminate parent (Win32 TerminateProcess -> bypasses Python finally/atexit!)
            parent.terminate()
            parent.wait(timeout=5)

            # Verify child process is terminated automatically by the Windows kernel via Job Object!
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            # SYNCHRONIZE (0x00100000)
            hchild = kernel32.OpenProcess(0x00100000, False, child_pid)
            if hchild:
                try:
                    # WAIT_OBJECT_0 = 0
                    res = kernel32.WaitForSingleObject(hchild, 3000)
                    self.assertEqual(res, 0, f"Child PID {child_pid} survived parent termination (wait={res})")
                finally:
                    kernel32.CloseHandle(hchild)
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=5)
            for strm in (parent.stdout, parent.stderr):
                if strm is not None:
                    strm.close()

    def test_compile_grammar_deep_copy_cache_isolates_requests(self) -> None:
        # Cached LLMatcher template must be cloned via deep_copy() so consuming tokens in
        # request A never mutates the cached template or request B!
        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.ltok = llguidance.LLTokenizer("byte")
        eng._grammar_cache_lock = threading.Lock()
        eng._grammar_cache = rs.collections.OrderedDict()

        schema = json.dumps({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        })
        m1 = eng.compile_grammar("json_schema", schema)
        m2 = eng.compile_grammar("json_schema", schema)
        self.assertEqual(len(eng._grammar_cache), 1)
        bm_init_1 = m1.compute_bitmask()
        bm_init_2 = m2.compute_bitmask()
        self.assertEqual(bm_init_1, bm_init_2)

        # Advance m1 all the way through '{"ok":true}' and stop
        for b in b'{"ok":true}':
            self.assertTrue(m1.consume_token(b))
        self.assertTrue(m1.is_stopped())

        # m2 and a newly fetched m3 must still start cleanly from the initial state!
        self.assertFalse(m2.is_stopped())
        self.assertEqual(m2.compute_bitmask(), bm_init_1)
        m3 = eng.compile_grammar("json_schema", schema)
        self.assertFalse(m3.is_stopped())
        self.assertEqual(m3.compute_bitmask(), bm_init_1)
        for b in b'{"ok":false}':
            self.assertTrue(m3.consume_token(b))
        self.assertTrue(m3.is_stopped())

    def test_encode_prompt_with_sys_prefix_matches_full_encode_with_and_without_bos(self) -> None:
        # Verify single-pass + LRU system-prefix tokenization produces bit-exact token IDs
        # compared to naive tok.encode(full) + len(tok.encode(sys)), including add_bos_token=True (MiniCPM5)
        # and fallback when boundary is unsafe!
        import re as _re

        class _MiniBpeTok:
            def __init__(self, add_bos: bool, extra_specials: Optional[Dict[str, int]] = None) -> None:
                self.special: Dict[str, int] = {"<s>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
                if extra_specials:
                    self.special.update(extra_specials)
                self.add_bos_token = add_bos
                self.bos_id = 1
                self._sp_re = _re.compile(
                    "(" + "|".join(_re.escape(k) for k in sorted(self.special, key=len, reverse=True)) + ")"
                )
                self.encode_calls = 0

            def encode(self, text: str, add_bos: bool = True) -> List[int]:
                self.encode_calls += 1
                if not text:
                    return []
                out: List[int] = []
                for seg in self._sp_re.split(text):
                    if not seg:
                        continue
                    if seg in self.special:
                        out.append(self.special[seg])
                    else:
                        out.extend(100 + b for b in seg.encode("utf-8"))
                if add_bos and self.add_bos_token and (not out or out[0] != self.bos_id):
                    out.insert(0, self.bos_id)
                return out

        for add_bos, xml_style in ((False, "qwen35"), (True, "minicpm5")):
            tok = _MiniBpeTok(add_bos=add_bos)
            eng = object.__new__(rs.RDNAInferenceEngine)
            eng.tok = tok
            eng._sys_tok_cache_lock = threading.Lock()
            eng._sys_tok_cache = rs.collections.OrderedDict()
            eng._im_start_boundary_safe = (
                ("<|im_start|>" in tok.special)
                and (tok._sp_re is not None)
                and not any(("<|im_start|>" in sp and len(sp) > len("<|im_start|>")) for sp in tok.special)
            )
            self.assertTrue(eng._im_start_boundary_safe)

            msgs_1 = [
                {"role": "system", "content": "You are Mira, a helpful assistant."},
                {"role": "user", "content": "Hello turn 1!"},
            ]
            msgs_2 = [
                {"role": "system", "content": "You are Mira, a helpful assistant."},
                {"role": "user", "content": "Different turn 2!"},
            ]
            p1, sys_end_1 = rs.RDNAInferenceEngine.format_chat_messages(msgs_1, xml_style=xml_style)
            p2, sys_end_2 = rs.RDNAInferenceEngine.format_chat_messages(msgs_2, xml_style=xml_style)
            ref1 = tok.encode(p1)
            ref1_sys = len(tok.encode(p1[:sys_end_1]))
            ref2 = tok.encode(p2)
            ref2_sys = len(tok.encode(p2[:sys_end_2]))

            tok.encode_calls = 0
            got1, got1_sys = eng.encode_prompt_with_sys_prefix(p1, sys_end_1)
            self.assertEqual(got1, ref1)
            self.assertEqual(got1_sys, ref1_sys)
            self.assertEqual(tok.encode_calls, 2)  # cold miss: sys + tail (single pass each)

            tok.encode_calls = 0
            got2, got2_sys = eng.encode_prompt_with_sys_prefix(p2, sys_end_2)
            self.assertEqual(got2, ref2)
            self.assertEqual(got2_sys, ref2_sys)
            self.assertEqual(tok.encode_calls, 1)  # warm hit: ONLY tail encoded!

        # Unsafe boundary cases: a special token spanning '\n<' or extending '<|im_start|>' -> must safely fall back!
        for bad_sp in ({"\n<|im_start|>": 9}, {"\n<": 9}):
            tok_unsafe = _MiniBpeTok(add_bos=False, extra_specials=bad_sp)
            eng_u = object.__new__(rs.RDNAInferenceEngine)
            eng_u.tok = tok_unsafe
            eng_u._sys_tok_cache_lock = threading.Lock()
            eng_u._sys_tok_cache = rs.collections.OrderedDict()
            eng_u._im_start_boundary_safe = (
                ("<|im_start|>" in tok_unsafe.special)
                and (tok_unsafe._sp_re is not None)
                and not any(
                    ("\n<" in sp) or (sp != "<|im_start|>" and ("<|im_start|>" in sp))
                    for sp in tok_unsafe.special
                )
            )
            self.assertFalse(eng_u._im_start_boundary_safe)
            p_u, s_u = rs.RDNAInferenceEngine.format_chat_messages(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], xml_style="qwen35"
            )
            got_u, got_su = eng_u.encode_prompt_with_sys_prefix(p_u, s_u)
            self.assertEqual(got_u, tok_unsafe.encode(p_u))
            # Because the special token merges across '\n<', s_ids is NOT a prefix of full p_ids -> s_len safely falls back to 0!
            self.assertEqual(got_su, 0)

    def test_device_arg_normalization_accepts_auto_and_nonneg_int_and_rejects_bad(self) -> None:
        self.assertEqual(rs._normalize_device_arg("auto"), "auto")
        self.assertEqual(rs._normalize_device_arg("AUTO"), "auto")
        self.assertEqual(rs._normalize_device_arg(-1), "auto")
        self.assertEqual(rs._normalize_device_arg("-1"), "auto")
        self.assertEqual(rs._normalize_device_arg(0), "0")
        self.assertEqual(rs._normalize_device_arg("0"), "0")
        self.assertEqual(rs._normalize_device_arg(1), "1")
        self.assertEqual(rs._normalize_device_arg(" 2 "), "2")
        for bad in (True, False, -2, "-2", 65, "65", "", "gfx1201", "auto0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rs._normalize_device_arg(bad)  # type: ignore[arg-type]


class TestAttentionFocusSteering(unittest.TestCase):
    def test_parse_attn_focus_layers_presets_and_bounds(self) -> None:
        # 9B Qwen3.5: 8 FA layers -> mid-late skips earliest 25% (layers 0,1), activates 2..7
        lo, hi, norm = rs.parse_attn_focus_layers("mid-late", 8)
        self.assertEqual((lo, hi, norm), (0b11111100, 0, "mid-late"))
        # 27B Qwen3.5: 16 FA layers -> mid-late activates 4..15
        lo16, hi16, _ = rs.parse_attn_focus_layers("mid-late", 16)
        self.assertEqual((lo16, hi16), (0xFFF0, 0))
        # High-word test (>32 FA layers)
        lo40, hi40, norm40 = rs.parse_attn_focus_layers([0, 31, 32, 39], 40)
        self.assertEqual(lo40, (1 << 0) | (1 << 31))
        self.assertEqual(hi40, (1 << 0) | (1 << 7))
        self.assertEqual(norm40, "0,31,32,39")
        # All / late / mid / none / explicit CSV
        self.assertEqual(rs.parse_attn_focus_layers("all", 6), (0b111111, 0, "all"))
        self.assertEqual(rs.parse_attn_focus_layers("late", 8), (0b11110000, 0, "late"))
        self.assertEqual(rs.parse_attn_focus_layers("mid", 8), (0b00111100, 0, "mid"))
        self.assertEqual(rs.parse_attn_focus_layers("none", 8), (0, 0, "none"))
        self.assertEqual(rs.parse_attn_focus_layers("5, 2, 5", 8), ((1 << 2) | (1 << 5), 0, "2,5"))
        for bad in ("9", "-1", "bogus", [True], [8], 123):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rs.parse_attn_focus_layers(bad, 8)  # type: ignore[arg-type]

    def test_normalize_attn_focus_config_and_request_spans_validation(self) -> None:
        dflt = rs.normalize_attn_focus_config(None, n_fa_layers=8)
        self.assertFalse(dflt["enabled"])
        self.assertEqual(dflt["system_prompt_boost"], 0.0)
        self.assertEqual(dflt["layers"], "mid-late")
        self.assertEqual(dflt["layer_mask_lo"], 0b11111100)
        self.assertEqual(dflt["skip_sink_tokens"], 4)

        cfg = rs.normalize_attn_focus_config(
            {"system_prompt_boost": 1.2, "gamma": 0.25, "ref_len": 2048, "max_boost": 2.0, "layers": "late"},
            n_fa_layers=8,
        )
        self.assertTrue(cfg["enabled"])
        self.assertAlmostEqual(cfg["system_prompt_boost"], 1.2)
        self.assertAlmostEqual(cfg["gamma"], 0.25)
        self.assertEqual(cfg["layer_mask_lo"], 0b11110000)

        for bad_cfg in (
            {"system_prompt_boost": -0.1},
            {"system_prompt_boost": 5.0},
            {"system_prompt_boost": 3.0},  # exceeds default hard cap max_boost=2.5
            {"system_prompt_boost": 10**400},  # OverflowError must map to ValueError
            {"system_prompt_boost": float("nan")},
            {"system_prompt_boost": True},
            {"system_prompt_boost": 2.0, "max_boost": 1.0},
            {"system_prompt_boost": 1.0, "max_boost": 0.0},
            {"gamma": 3.0},
            {"ref_len": 0.0},
            {"skip_sink_tokens": 99},
            {"enabled": "yes"},
        ):
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    rs.normalize_attn_focus_config(bad_cfg, n_fa_layers=8)

        # Explicit max_boost raising allows >2.5 up to ATTN_FOCUS_MAX_BOOST (4.0)
        cfg_hi = rs.normalize_attn_focus_config({"system_prompt_boost": 3.0, "max_boost": 3.5}, n_fa_layers=8)
        self.assertTrue(cfg_hi["enabled"])
        self.assertAlmostEqual(cfg_hi["system_prompt_boost"], 3.0)
        self.assertAlmostEqual(cfg_hi["max_boost"], 3.5)

        spans = rs.normalize_request_attn_focus_spans(
            [{"text": "Rule A", "boost": 1.5}, {"start": 4, "end": 50, "boost": 0.8}], max_ctx=1024
        )
        self.assertEqual(len(spans), 2)
        for bad_sp in (
            [{"start": 10, "end": 10, "boost": 1.0}],
            [{"start": 0, "end": 2048, "boost": 1.0}],
            [{"text": "x", "start": 0, "end": 5, "boost": 1.0}],
            [{"text": "", "boost": 1.0}],
            [{"start": 0, "end": 5, "boost": 9.0}],
            [{"start": 0, "end": 5, "boost": 10**400}],
            [{"start": 0, "end": 5, "boost": 1.0}] * 17,
        ):
            with self.subTest(bad_sp=bad_sp):
                with self.assertRaises(ValueError):
                    rs.normalize_request_attn_focus_spans(bad_sp, max_ctx=1024)

    def test_compute_system_prompt_focus_span_skips_sink_and_chatml_markers(self) -> None:
        import re as _re
        special = {"<s>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
        sp_re = _re.compile("(" + "|".join(_re.escape(k) for k in sorted(special, key=len, reverse=True)) + ")")

        def enc(txt: str) -> List[int]:
            out: List[int] = []
            for seg in sp_re.split(txt):
                if not seg:
                    continue
                if seg in special:
                    out.append(special[seg])
                else:
                    out.extend(100 + b for b in seg.encode("utf-8"))
            return out

        for xml_style in ("qwen35", "minicpm5"):
            msgs = [
                {"role": "system", "content": "Always reply in concise Traditional Chinese."},
                {"role": "user", "content": "Hello"},
            ]
            prompt, sys_end, _ = rs.RDNAInferenceEngine.format_chat_messages_with_cuts(msgs, xml_style=xml_style)
            p_ids = enc(prompt)
            sys_ids = enc(prompt[:sys_end])
            span = rs.compute_system_prompt_focus_span(prompt, p_ids, sys_end, len(sys_ids), enc, skip_sink_tokens=4)
            self.assertIsNotNone(span)
            assert span is not None
            s0, s1 = span
            hdr = "<s><|im_start|>system\n" if xml_style == "minicpm5" else "<|im_start|>system\n"
            ftr = "<|im_end|>\n"
            self.assertGreaterEqual(s0, max(4, len(enc(hdr))))
            self.assertEqual(s1, len(sys_ids) - len(enc(ftr)))
            self.assertLess(s0, s1)

    def test_cmd_info_64byte_and_cmd_set_attn_focus_wire_and_caching(self) -> None:
        import struct
        cli = object.__new__(rs.RDNADaemonClient)
        # 64-byte v2.19.0 D_CMD_INFO frame with bit7=128 (attn_focus) and n_fa_layers=8
        raw64 = struct.pack("<8iQI4ii", 248320, 4096, 32, 151645, 151645, 0, 0, 16384, 123456, 1 | 2 | 4 | 128, 0, 0, 0, 0, 8)
        calls: List[Tuple[int, bytes]] = []
        rpc_override: Dict[int, bytes] = {}

        def fake_rpc(op: int, payload: bytes = b"") -> bytes:
            calls.append((op, payload))
            if op in rpc_override:
                return rpc_override[op]
            if op == rs.D_CMD_INFO:
                return raw64
            return struct.pack("<i", 0)

        cli._rpc = fake_rpc
        info = cli.cmd_info()
        self.assertTrue(info["has_attn_focus"])
        self.assertEqual(info["n_fa_layers"], 8)

        # Malformed / truncated D_CMD_INFO frames must fail loudly (while 40-byte legacy frame remains valid)
        raw40 = struct.pack("<8iQ", 248320, 4096, 32, 1, 1, 0, 0, 16384, 1024)
        rpc_override[rs.D_CMD_INFO] = raw40
        info40 = cli.cmd_info()
        self.assertFalse(info40["has_attn_focus"])
        self.assertEqual(info40["caps"], 0)
        for bad_info in (
            b"\x00" * 39,
            raw40 + b"\x80",       # 41-byte partial caps word
            raw40 + b"\x80\x00\x00",  # 43-byte partial caps word
            struct.pack("<8iQI", 248320, 4096, 32, 1, 1, 0, 0, 16384, 0, 128),  # caps&128 but <64B
            struct.pack("<8iQI", 248320, 4096, 32, 1, 1, 0, 0, 16384, 0, 32),   # caps&32 but <60B
            struct.pack("<8iQI4ii", 248320, 4096, 32, 1, 1, 0, 0, 16384, 0, 128, 0, 0, 0, 0, 0),   # n_fa=0
            struct.pack("<8iQI4ii", 248320, 4096, 32, 1, 1, 0, 0, 16384, 0, 128, 0, 0, 0, 0, 65),  # n_fa=65
        ):
            rpc_override[rs.D_CMD_INFO] = bad_info
            with self.assertRaises(RuntimeError):
                cli.cmd_info()
        rpc_override.clear()

        cli.has_attn_focus = True
        cli.n_fa_layers = 8
        cli.has_full_kv_ckpt = True
        cli.has_ckpt_drop = False
        cli.checkpoints = {}
        cli.checkpoint_focus = {}
        cli._slot_lru = rs.collections.OrderedDict()
        cli._last_attn_focus_wire = None

        calls.clear()
        self.assertTrue(cli.cmd_set_attn_focus([(4, 60, 1.0)], 0xFC, 0, 0.2, 1024.0, 2.5))
        self.assertEqual(len(calls), 1)
        op, body = calls[0]
        self.assertEqual(op, rs.D_CMD_SET_ATTN_FOCUS)
        self.assertEqual(len(body), 24 + 12)
        n_sp, m_lo, m_hi, gam, rlen, mxb = struct.unpack("<3I3f", body[:24])
        st_p, en_p, bv = struct.unpack("<2if", body[24:36])
        self.assertEqual((n_sp, m_lo, m_hi, st_p, en_p), (1, 0xFC, 0, 4, 60))
        self.assertAlmostEqual(gam, 0.2, places=5)
        self.assertAlmostEqual(rlen, 1024.0, places=3)
        self.assertAlmostEqual(mxb, 2.5, places=5)
        self.assertAlmostEqual(bv, 1.0, places=5)

        # Identical second call must be deduplicated (0 RPCs!)
        self.assertTrue(cli.cmd_set_attn_focus([(4, 60, 1.0)], 0xFC, 0, 0.2, 1024.0, 2.5))
        self.assertEqual(len(calls), 1)

        # Distinct float32 wire value (differs in 7th decimal digit, previously collided under round(..., 6)) MUST send RPC!
        b_next = 1.00000024  # distinct IEEE-754 float32 from 1.0f
        self.assertNotEqual(struct.pack("<f", 1.0), struct.pack("<f", b_next))
        self.assertTrue(cli.cmd_set_attn_focus([(4, 60, b_next)], 0xFC, 0, 0.2, 1024.0, 2.5))
        self.assertEqual(len(calls), 2)

        # Invalid spans / oversized masks / malformed types / boost>max_boost must raise ValueError
        for bad_args in (
            ([(10, 10, 1.0)], 0xFC, 0, 0.0, 1024.0, 2.5),      # end <= start
            ([(4, 10, 0.0)], 0xFC, 0, 0.0, 1024.0, 2.5),       # non-positive boost
            ([(4, 10, 1.0)] * 17, 0xFC, 0, 0.0, 1024.0, 2.5),  # >16 spans
            ([(4, 10, 1.0)], 1 << 8, 0, 0.0, 1024.0, 2.5),     # bit 8 >= n_fa_layers (8)
            ([(4, 10, 1.0)], 1 << 32, 0, 0.0, 1024.0, 2.5),    # mask_lo > UINT32_MAX (no silent clear!)
            ([(4, 10, 1.0)], 0xFC, -1, 0.0, 1024.0, 2.5),      # negative mask_hi
            ([123], 0xFC, 0, 0.0, 1024.0, 2.5),                # malformed span entry (no TypeError)
            ([(4, 1 << 31, 1.0)], 0xFC, 0, 0.0, 1024.0, 2.5),  # int32 overflow (no struct.error)
            ([(4, 10, 1.0)], 0xFC, 0, True, 1024.0, 2.5),      # bool scalar rejected
            ([(4, 10, 2.0)], 0xFC, 0, 0.0, 1024.0, 1.5),       # span boost > payload max_boost
            ([(4, 10, 1e-50)], 0xFC, 0, 0.0, 1024.0, 2.5),     # float32 underflow to 0.0f rejected
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(ValueError):
                    cli.cmd_set_attn_focus(*bad_args)  # type: ignore[arg-type]

        # Rejected D_CMD_SET_ATTN_FOCUS / D_CMD_RESET status codes must raise RuntimeError
        rpc_override[rs.D_CMD_SET_ATTN_FOCUS] = struct.pack("<i", -2)
        with self.assertRaises(RuntimeError):
            cli.cmd_set_attn_focus([(4, 60, 1.2)], 0xFC, 0, 0.2, 1024.0, 2.5)
        rpc_override.clear()

        rpc_override[rs.D_CMD_RESET] = struct.pack("<i", -1)
        with self.assertRaises(RuntimeError):
            cli.cmd_reset(clear_ckpts=False)
        rpc_override.clear()

        # Reset invalidates cache, so re-applying sends RPC again!
        cli.cmd_reset(clear_ckpts=False)
        self.assertIsNone(cli._last_attn_focus_wire)
        self.assertTrue(cli.cmd_set_attn_focus([(4, 60, b_next)], 0xFC, 0, 0.2, 1024.0, 2.5))
        self.assertEqual(calls[-1][0], rs.D_CMD_SET_ATTN_FOCUS)

    def test_sys_prefix_checkpoint_prefilled_without_focus_for_boost_invariance(self) -> None:
        # Invariant: System Prompt Host-RAM checkpoint [0..sys_prefix_len) MUST be prefilled with
        # Attention Focus OFF, then Focus turns ON right before delta tokens [sys_prefix_len..N)!
        trace: List[Tuple[str, Any]] = []

        class _MockDaemon:
            has_full_kv_ckpt = True
            has_mtp = False
            has_attn_focus = True
            n_fa_layers = 8
            _sys_slots = (0, 1, 2, 3)
            _turn_slots = (4, 5, 6, 7)

            def __init__(self) -> None:
                self.active_tokens: List[int] = []
                self.checkpoints: Dict[int, Tuple[int, ...]] = {}
                self.checkpoint_focus: Dict[int, bytes] = {}
                self._slot_lru: "rs.collections.OrderedDict[int, int]" = rs.collections.OrderedDict()

            def _main_sys_slots(self) -> Tuple[int, ...]:
                return (0, 1)

            def _aux_sys_slots(self) -> Tuple[int, ...]:
                return (2, 3)

            def _pick_lru_slot(self, pool: Tuple[int, ...]) -> int:
                for s in pool:
                    if s not in self.checkpoints:
                        return s
                return pool[0]

            def cmd_reset(self, clear_ckpts: bool = True) -> None:
                trace.append(("reset", clear_ckpts))

            def cmd_ckpt_restore(self, slot: int, pos: int) -> bool:
                trace.append(("restore", (slot, pos)))
                return True

            def cmd_ckpt_save(self, slot: int, toks: List[int], allowed_victims: Any = None) -> bool:
                self.checkpoints[slot] = tuple(toks)
                self._slot_lru[slot] = len(toks)
                self._slot_lru.move_to_end(slot)
                trace.append(("save", (slot, len(toks))))
                return True

            def cmd_set_attn_focus(self, *args: Any) -> bool:
                trace.append(("focus", "ON" if (args and args[0]) else "OFF"))
                return True

            def cmd_prefill(self, pos: int, toks: List[int], **kwargs: Any) -> float:
                trace.append(("prefill", (pos, len(toks))))
                return 1.0

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _MockDaemon()  # type: ignore[assignment]
        prompt_ids = list(range(10, 130))  # 120 tokens, sys_prefix_len = 80
        payload_10 = ([(4, 78, 1.0)], 0xFC, 0, 0.0, 1024.0, 2.5)
        payload_15 = ([(4, 78, 1.5)], 0xFC, 0, 0.0, 1024.0, 2.5)
        wire_10 = rs._serialize_attn_focus_wire(*payload_10)

        # Turn 1 (cache miss): reset -> focus OFF -> prefill [0..80) -> save ckpt -> focus ON -> prefill [80..120)
        eng._prepare_prefix_and_prefill(prompt_ids, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=payload_10, focus_enable_pos=80)
        self.assertEqual(
            trace,
            [
                ("reset", False),
                ("focus", "OFF"),
                ("prefill", (0, 80)),
                ("save", (0, 80)),
                ("focus", "ON"),
                ("prefill", (80, 40)),
            ],
        )
        # Save focus-dependent turn checkpoint at length 120 (slot 4)
        eng._save_turn_checkpoint(prompt_ids, focus_wire=wire_10, focus_enable_pos=80)
        self.assertEqual(eng.daemon.checkpoint_focus[0], (b"", 0))
        self.assertEqual(eng.daemon.checkpoint_focus[4], (wire_10, 80))

        # Turn 2 (same boost=1.0 extending turn 1 -> 150 toks): MUST restore slot 4 (120 toks)!
        prompt_t2 = prompt_ids + list(range(500, 530))
        trace.clear()
        cached2, _ = eng._prepare_prefix_and_prefill(
            prompt_t2, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=payload_10, focus_enable_pos=80
        )
        self.assertEqual(cached2, 120)
        self.assertEqual(trace[0], ("restore", (4, 120)))

        # Turn 2b (IDENTICAL wire payload_10 but DIFFERENT focus_enable_pos=78 vs 80!):
        # MUST NOT restore slot 4 (saved under enable_pos=80) NOR slot 0 (pos=80 > 78)!
        trace.clear()
        cached2b, _ = eng._prepare_prefix_and_prefill(
            prompt_t2, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=payload_10, focus_enable_pos=78
        )
        self.assertEqual(cached2b, 0)
        self.assertEqual(trace[0], ("reset", False))

        # Reset mock cleanly for Turns 3..5
        eng.daemon.checkpoints = {0: tuple(prompt_ids[:80]), 4: tuple(prompt_ids)}
        eng.daemon.checkpoint_focus = {0: (b"", 0), 4: (wire_10, 80)}

        # Turn 3 (boost DISABLED on same 150-tok history): MUST NOT restore focus-contaminated slot 4!
        # Must fall back to boost-invariant sys slot 0 (80 toks)!
        trace.clear()
        cached3, _ = eng._prepare_prefix_and_prefill(
            prompt_t2, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=None, focus_enable_pos=1 << 62
        )
        self.assertEqual(cached3, 80)
        self.assertEqual(trace[0], ("restore", (0, 80)))
        self.assertEqual(trace[1], ("focus", "OFF"))
        # Turn 3 saved unboosted hist checkpoint at slot 5 (tag (b"", 0)) without colliding with slot 4 (tag (wire_10, 80))
        self.assertIn(5, eng.daemon.checkpoints)
        self.assertEqual(eng.daemon.checkpoint_focus[5], (b"", 0))

        # Turn 4 (boost CHANGED to 1.5): MUST NOT restore slot 4 (1.0) or slot 5 (OFF)! Falls back to sys slot 0 (80)!
        trace.clear()
        cached4, _ = eng._prepare_prefix_and_prefill(
            prompt_t2, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=payload_15, focus_enable_pos=80
        )
        self.assertEqual(cached4, 80)
        self.assertEqual(trace[0], ("restore", (0, 80)))
        self.assertEqual(trace[1], ("focus", "ON"))

        # Turn 5 (explicit inner span ending at 20 < sys_prefix_len=80): MUST NOT reuse unboosted slot 0 at 80!
        payload_inner = ([(4, 20, 1.0)], 0xFC, 0, 0.0, 1024.0, 2.5)
        trace.clear()
        cached5, _ = eng._prepare_prefix_and_prefill(
            prompt_ids, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=payload_inner, focus_enable_pos=20
        )
        self.assertEqual(cached5, 0)
        self.assertEqual(
            trace,
            [
                ("reset", False),
                ("focus", "OFF"),
                ("prefill", (0, 20)),
                ("focus", "ON"),
                ("prefill", (20, 60)),
                ("save", (1, 80)),
                ("prefill", (80, 40)),
            ],
        )
        self.assertEqual(eng.daemon.checkpoint_focus[1], (rs._serialize_attn_focus_wire(*payload_inner), 20))

        # Legacy !has_full_kv_ckpt mode: identical wire with different focus_enable_pos (80 vs 78) MUST NOT reuse!
        eng.daemon.has_full_kv_ckpt = False
        eng.daemon.checkpoints = {1: tuple(prompt_ids)}
        eng.daemon.checkpoint_focus = {1: (wire_10, 80)}
        eng.daemon.active_tokens = list(prompt_ids)
        eng.daemon.active_focus_wire = wire_10
        eng.daemon.active_focus_enable_pos = 80
        trace.clear()
        cached_leg, _ = eng._prepare_prefix_and_prefill(
            prompt_t2, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=payload_10, focus_enable_pos=78
        )
        self.assertEqual(cached_leg, 0)
        self.assertEqual(trace[0], ("reset", True))

    def test_short_system_prompt_under_64_tokens_still_splits_for_prefix_invariance(self) -> None:
        trace: List[Tuple[str, Any]] = []

        class _MockDaemon:
            has_full_kv_ckpt = True
            has_mtp = False
            has_attn_focus = True
            n_fa_layers = 8
            _sys_slots = (0, 1, 2, 3)
            _turn_slots = (4, 5, 6, 7)

            def __init__(self) -> None:
                self.active_tokens: List[int] = []
                self.checkpoints: Dict[int, Tuple[int, ...]] = {}
                self.checkpoint_focus: Dict[int, bytes] = {}

            def cmd_reset(self, clear_ckpts: bool = True) -> None:
                trace.append(("reset", clear_ckpts))

            def cmd_set_attn_focus(self, *args: Any) -> bool:
                trace.append(("focus", "ON" if (args and args[0]) else "OFF"))
                return True

            def cmd_prefill(self, pos: int, toks: List[int], **kwargs: Any) -> float:
                trace.append(("prefill", (pos, len(toks), bool(kwargs.get("compute_last_logits")))))
                return 1.0

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _MockDaemon()  # type: ignore[assignment]
        prompt_ids = list(range(1, 61))  # 60 tokens total, short sys_prefix_len = 24 (< 64!)
        payload = ([(4, 22, 1.0)], 0xFC, 0, 0.0, 1024.0, 2.5)
        eng._prepare_prefix_and_prefill(prompt_ids, sys_prefix_len=24, hist_prefix_len=0, attn_focus_payload=payload, focus_enable_pos=24)
        self.assertEqual(
            trace,
            [
                ("reset", False),
                ("focus", "OFF"),
                ("prefill", (0, 24, False)),
                ("focus", "ON"),
                ("prefill", (24, 36, True)),
            ],
        )

    def test_bpe_start_boundary_merge_kmp_fallback_and_combined_span_limits(self) -> None:
        # Mock tokenizer where "ab" + "cd" merges "b"+"c" into a single token (999) when encoded together!
        class _MergeTok:
            def encode(self, text: str) -> List[int]:
                out: List[int] = []
                i = 0
                while i < len(text):
                    if text[i : i + 2] == "bc":
                        out.append(999)
                        i += 2
                    else:
                        out.append(ord(text[i]))
                        i += 1
                return out

        class _StubD:
            has_attn_focus = True
            n_fa_layers = 8

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _StubD()  # type: ignore[assignment]
        eng.tok = _MergeTok()  # type: ignore[assignment]
        eng.add_bos = False
        eng.bos_id = None

        # Verify KMP directly on overlapping patterns
        self.assertEqual(rs._find_subsequence_kmp([1, 1, 2, 1, 1, 1, 2], [1, 1, 1, 2]), 3)
        self.assertEqual(rs._find_subsequence_kmp([1, 2, 3], [4]), -1)

        # "ab" -> [97, 98]; "abcd" -> [97, 999, 100]; "cd" alone -> [99, 100] (not present due to BPE merge!)
        # "ab" ends at 2, "abcd" ends at 3 -> prompt_ids[:3] == p_until ([97, 999, 100]) WAS True,
        # while prompt_ids[:2] ([97, 999]) != p_before ([97, 98])! Must NOT return bogus (2, 3)!
        prompt = "abcd_cd"
        p_ids = eng.tok.encode(prompt)  # [97, 999, 100, 95, 99, 100]
        cfg_off = rs.normalize_attn_focus_config(None, n_fa_layers=8)
        payload, en_pos = eng._resolve_attn_focus(
            prompt_text=prompt,
            prompt_ids=p_ids,
            sys_end_char=0,
            sys_prefix_len=0,
            cfg=cfg_off,
            extra_spans=[{"text": "cd", "boost": 1.0}],
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        # KMP fallback must find the real unmerged [99, 100] at indices [4, 6), NOT shifted [2, 3)!
        self.assertEqual(payload[0], [(4, 6, 1.0)])
        self.assertEqual(en_pos, 6)

        # Explicit numeric span with end > len(prompt_ids) must raise ValueError (never silently clip)
        with self.assertRaises(ValueError):
            eng._resolve_attn_focus(
                prompt_text=prompt,
                prompt_ids=p_ids,
                sys_end_char=0,
                sys_prefix_len=0,
                cfg=cfg_off,
                extra_spans=[{"start": 0, "end": len(p_ids) + 1, "boost": 1.0}],
            )

        # Combined capacity: 1 automatic system span + 16 explicit spans = 17 > 16 must raise ValueError
        sys_prompt = "<|im_start|>system\n0123456789abcdef<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        sys_end = sys_prompt.index("<|im_start|>user")
        sp_ids = eng.tok.encode(sys_prompt)
        s_len = len(eng.tok.encode(sys_prompt[:sys_end]))
        cfg_on = rs.normalize_attn_focus_config({"system_prompt_boost": 1.0}, n_fa_layers=8)
        sixteen = [{"start": 0, "end": 2, "boost": 0.5}] * 16
        with self.assertRaises(ValueError):
            eng._resolve_attn_focus(
                prompt_text=sys_prompt,
                prompt_ids=sp_ids,
                sys_end_char=sys_end,
                sys_prefix_len=s_len,
                cfg=cfg_on,
                extra_spans=sixteen,
            )

    def test_concurrent_set_attn_focus_returns_committed_snapshot(self) -> None:
        class _StubD:
            has_attn_focus = True
            n_fa_layers = 8

        # Test BOTH steady-state concurrent writes AND concurrent first-initialization on bare instances!
        for _ in range(15):
            eng = object.__new__(rs.RDNAInferenceEngine)
            eng.daemon = _StubD()  # type: ignore[assignment]
            errors: List[str] = []
            barrier = threading.Barrier(8)
            valid_boosts = {round(0.1 * (i + 1), 3) for i in range(8)}

            def worker(tid: int) -> None:
                barrier.wait()
                b_val = round(0.1 * (tid + 1), 3)
                g_val = round(0.05 * (tid + 1), 3)
                for _ in range(10):
                    snap = eng.set_attn_focus({"system_prompt_boost": b_val, "gamma": g_val})
                    if abs(snap["system_prompt_boost"] - b_val) > 1e-9 or abs(snap["gamma"] - g_val) > 1e-9:
                        errors.append(f"tid={tid} expected ({b_val},{g_val}) got ({snap['system_prompt_boost']},{snap['gamma']})")
                        break

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            # Final committed state must NEVER revert to default 0.0 due to lazy init race!
            self.assertIn(round(eng.get_attn_focus()["system_prompt_boost"], 3), valid_boosts)

    def test_rest_attention_focus_endpoints_and_400_validation(self) -> None:
        from fastapi.testclient import TestClient

        class _StubProc:
            def poll(self) -> Optional[int]:
                return None

        class _StubDaemon:
            proc = _StubProc()
            has_mtp = False
            has_dflash = False
            has_cpu_embd = False
            has_cpu_moe = False
            has_full_kv_ckpt = True
            has_trunk_k3 = True
            has_attn_focus = True
            n_fa_layers = 8
            kv_mode = "q8_0"
            pp_mode = "auto"
            max_ctx_toks = 4096
            n_vocab = 256
            mtp_k = 1
            use_fr_spec = False

        captured_gen_kwargs: List[Dict[str, Any]] = []

        class _StubTok:
            def encode(self, text: str) -> List[int]:
                return [10 + (b % 200) for b in text.encode("utf-8")]

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _StubDaemon()  # type: ignore[assignment]
        eng.tok = _StubTok()  # type: ignore[assignment]
        eng.add_bos = False
        eng.bos_id = None
        eng.model_id = "test-model"
        eng.xml_style = "qwen35"
        eng.tool_call_start_id = None
        eng.tool_call_end_id = None
        eng.think_start_id = None
        eng.think_end_id = None
        eng._phrase_rules_lock = threading.Lock()
        eng._phrase_rules_path = None
        eng._phrase_rules = rs.normalize_phrase_rules(None)
        eng._phrase_rules_last_error = None

        def _fake_encode_with_cuts(prompt_text: str, s_cut: int, h_cut: int) -> Tuple[List[int], int, int]:
            p = eng.tok.encode(prompt_text)
            s_len = len(eng.tok.encode(prompt_text[:s_cut])) if s_cut > 0 else 0
            h_len = len(eng.tok.encode(prompt_text[:h_cut])) if h_cut > 0 else 0
            return p, s_len, h_len

        def _fake_generate_stream(**kwargs: Any) -> Any:
            captured_gen_kwargs.append(kwargs)
            yield {"type": "delta", "text": "ok"}
            yield {
                "type": "done",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": len(kwargs["prompt_ids"]), "cached_tokens": 0, "completion_tokens": 1, "total_tokens": len(kwargs["prompt_ids"]) + 1},
                "timings": {},
            }

        eng._encode_prompt_with_cuts = _fake_encode_with_cuts  # type: ignore[method-assign]
        eng.generate_stream = _fake_generate_stream  # type: ignore[method-assign]

        app = rs.create_app(eng)
        client = TestClient(app)

        r0 = client.get("/v1/attention-focus")
        self.assertEqual(r0.status_code, 200)
        self.assertFalse(r0.json()["enabled"])
        self.assertTrue(r0.json()["supported"])
        self.assertEqual(r0.json()["n_fa_layers"], 8)

        # Nested attention_focus override while server default is OFF must auto-derive enabled=True!
        captured_gen_kwargs.clear()
        r_nested = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "Follow all rules carefully."},
                    {"role": "user", "content": "hi"},
                ],
                "attention_focus": {"system_prompt_boost": 1.0},
            },
        )
        self.assertEqual(r_nested.status_code, 200)
        self.assertEqual(len(captured_gen_kwargs), 1)
        self.assertTrue(captured_gen_kwargs[0]["attn_focus_config"]["enabled"])
        self.assertAlmostEqual(captured_gen_kwargs[0]["attn_focus_config"]["system_prompt_boost"], 1.0)
        self.assertIsNotNone(captured_gen_kwargs[0]["resolved_attn_focus"][0])

        # Nested max_boost: null MUST preserve inherited server cap (e.g. 0.5) instead of widening to 2.5!
        r_low_cap = client.put("/v1/attention-focus", json={"system_prompt_boost": 0.4, "max_boost": 0.5})
        self.assertEqual(r_low_cap.status_code, 200)
        r_null_cap_bypass = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "attention_focus": {"max_boost": None},
                "system_prompt_boost": 1.0,
            },
        )
        self.assertEqual(r_null_cap_bypass.status_code, 400)
        # Reset server default cap back to 2.5 and verify max_boost: null still works cleanly without TypeError
        self.assertEqual(client.put("/v1/attention-focus", json={"system_prompt_boost": 0.0, "max_boost": 2.5}).status_code, 200)
        captured_gen_kwargs.clear()
        r_null_cap = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "attention_focus": {"max_boost": None},
                "system_prompt_boost": 1.0,
            },
        )
        self.assertEqual(r_null_cap.status_code, 200)
        self.assertAlmostEqual(captured_gen_kwargs[0]["attn_focus_config"]["max_boost"], 2.5)
        self.assertTrue(captured_gen_kwargs[0]["attn_focus_config"]["enabled"])

        # Hard cap enforcement: top-level boost > max_boost must return HTTP 400 (never silently bump cap!)
        r_over_cap = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "system_prompt_boost": 3.0},
        )
        self.assertEqual(r_over_cap.status_code, 400)

        r_nested_over_cap = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "attention_focus": {"max_boost": 1.5},
                "system_prompt_boost": 2.0,
            },
        )
        self.assertEqual(r_nested_over_cap.status_code, 400)

        # Overflowing integer must return HTTP 400 (not 500 OverflowError)
        r_ovf = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "system_prompt_boost": 10**400},
        )
        self.assertEqual(r_ovf.status_code, 400)

        # Out-of-prompt-bounds explicit span must return HTTP 400 even for stream=True!
        r_oob = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "attention_focus": [{"start": 0, "end": 999, "boost": 1.0}],
            },
        )
        self.assertEqual(r_oob.status_code, 400)

        r1 = client.put("/v1/attention-focus", json={"system_prompt_boost": 1.0, "gamma": 0.15, "layers": "mid-late"})
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.json()["enabled"])
        self.assertAlmostEqual(r1.json()["system_prompt_boost"], 1.0)
        self.assertAlmostEqual(r1.json()["gamma"], 0.15)

        rh = client.get("/health")
        self.assertEqual(rh.status_code, 200)
        self.assertTrue(rh.json()["attention_focus"]["enabled"])

        r_bad = client.put("/v1/attention-focus", json={"system_prompt_boost": 9.9})
        self.assertEqual(r_bad.status_code, 400)

        r_req_bad = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "system_prompt_boost": -1.0},
        )
        self.assertEqual(r_req_bad.status_code, 400)

    def test_generate_stream_resolves_attn_focus_before_daemon_lock(self) -> None:
        events: List[str] = []

        class _TrackLock:
            def __enter__(self) -> "_TrackLock":
                events.append("lock_enter")
                return self

            def __exit__(self, *args: Any) -> None:
                events.append("lock_exit")

        class _StopNow(RuntimeError):
            pass

        class _MockDaemon:
            lock = _TrackLock()
            max_ctx_toks = 4096
            has_attn_focus = True
            has_mtp = False
            n_fa_layers = 8

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _MockDaemon()  # type: ignore[assignment]
        eng._fr_profiles = {}
        eng.xml_style = "qwen35"

        def _track_resolve(*args: Any, **kwargs: Any) -> Tuple[None, int]:
            events.append("resolve_focus")
            return None, 1 << 62

        def _stop_prepare(*args: Any, **kwargs: Any) -> Tuple[int, float]:
            events.append("prepare")
            raise _StopNow()

        eng._resolve_attn_focus = _track_resolve  # type: ignore[method-assign]
        eng._prepare_prefix_and_prefill = _stop_prepare  # type: ignore[method-assign]
        eng.id_to_bytes = [b"a"] * 16
        eng.special_set = set()

        with self.assertRaises(_StopNow):
            list(eng.generate_stream("hello", prompt_ids=[1, 2, 3], sys_prefix_len=0, hist_prefix_len=0))
        self.assertEqual(events, ["resolve_focus", "lock_enter", "prepare", "lock_exit"])


class TestV220FixesAndOptimizations(unittest.TestCase):
    def test_p1_1_pasta_min_q_pos_wire_compat_and_zero_setattr(self) -> None:
        # Static hygiene: zero setattr() calls in rdna_server.py
        src = (Path(__file__).resolve().parent / "rdna_server.py").read_text(encoding="utf-8")
        self.assertNotIn("setattr(", src, "rdna_server.py must not use setattr()")

        # 3-tuple and 4-tuple with min_q_pos == end -> compact 12B/span wire (<2if)
        w12_a = rs._serialize_attn_focus_wire([(4, 78, 1.0)], 0xFC, 0, 0.0, 1024.0, 2.5)
        w12_b = rs._serialize_attn_focus_wire([(4, 78, 1.0, 78)], 0xFC, 0, 0.0, 1024.0, 2.5)
        self.assertEqual(len(w12_a), 24 + 12)
        self.assertEqual(w12_a, w12_b)

        # 4-tuple with min_q_pos > end -> extended v2 16B/span wire (<3if: start, end, min_q_pos, boost)
        w16 = rs._serialize_attn_focus_wire([(4, 78, 1.0, 80)], 0xFC, 0, 0.0, 1024.0, 2.5)
        self.assertEqual(len(w16), 24 + 16)
        s, e, mq, b = struct.unpack("<3if", w16[24:])
        self.assertEqual((s, e, mq), (4, 78, 80))
        self.assertAlmostEqual(b, 1.0, places=5)

        # Legacy daemon downgrade (include_min_q_pos=False) strips back to 12B wire
        w12_down = rs._serialize_attn_focus_wire(
            [(4, 78, 1.0, 80)], 0xFC, 0, 0.0, 1024.0, 2.5, include_min_q_pos=False
        )
        self.assertEqual(w12_down, w12_a)

        # Strict validation rejects min_q_pos < end, bool, float, or overflow
        for bad_span in [
            (4, 78, 1.0, 77),
            (4, 78, 1.0, True),
            (4, 78, 1.0, 80.5),
            (4, 78, 1.0, 0x80000000),
        ]:
            with self.assertRaises(ValueError):
                rs._serialize_attn_focus_wire([bad_span], 0xFC, 0)  # type: ignore[list-item]

        # _resolve_attn_focus sets min_q_pos = sys_prefix_len on sys_span when ChatML footer shrinks end!
        class _FooterTok:
            def encode(self, text: str) -> List[int]:
                # Map "<|im_start|>system\n" -> [1,2], "<|im_end|>\n" -> [3,4], other chars -> [10+ord(c)%200]
                out: List[int] = []
                i = 0
                while i < len(text):
                    if text.startswith("<|im_start|>system\n", i):
                        out.extend([1, 2])
                        i += len("<|im_start|>system\n")
                    elif text.startswith("<|im_end|>\n", i):
                        out.extend([3, 4])
                        i += len("<|im_end|>\n")
                    else:
                        out.append(10 + (ord(text[i]) % 200))
                        i += 1
                return out

        class _StubD:
            has_attn_focus = True
            has_attn_focus_v2 = True
            n_fa_layers = 8

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _StubD()  # type: ignore[assignment]
        eng.tok = _FooterTok()  # type: ignore[assignment]
        eng.add_bos = False
        eng.bos_id = None

        prompt = "<|im_start|>system\n0123456789abcdef<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n"
        sys_end = prompt.index("<|im_start|>user")
        p_ids = eng.tok.encode(prompt)
        sys_len = len(eng.tok.encode(prompt[:sys_end]))
        cfg = rs.normalize_attn_focus_config({"system_prompt_boost": 1.0, "skip_sink_tokens": 4}, n_fa_layers=8)
        payload, en_pos = eng._resolve_attn_focus(
            prompt_text=prompt, prompt_ids=p_ids, sys_end_char=sys_end, sys_prefix_len=sys_len, cfg=cfg
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(en_pos, sys_len)
        # sys_span end = sys_len - 2 (footer length = 2), min_q_pos = sys_len -> 4-tuple!
        self.assertEqual(len(payload[0]), 1)
        self.assertEqual(payload[0][0], (4, sys_len - 2, 1.0, sys_len))

        # cmd_set_attn_focus honors has_attn_focus_v2 flag (16B when True, 12B when False)
        sent_wires: List[bytes] = []
        d_cli = object.__new__(rs.RDNADaemonClient)
        d_cli.has_attn_focus = True
        d_cli.n_fa_layers = 8
        d_cli._last_attn_focus_wire = None
        d_cli._rpc = lambda op, pl=b"": (sent_wires.append(pl), struct.pack("<i", 0))[1]  # type: ignore[method-assign]
        d_cli.has_attn_focus_v2 = True
        d_cli.cmd_set_attn_focus(*payload)
        self.assertEqual(len(sent_wires[-1]), 24 + 16)
        d_cli.has_attn_focus_v2 = False
        d_cli._last_attn_focus_wire = None
        d_cli.cmd_set_attn_focus(*payload)
        self.assertEqual(len(sent_wires[-1]), 24 + 12)

    def test_p1_4_causal_prefix_focus_tag_restores_turn_slot_hits(self) -> None:
        trace: List[Tuple[str, Any]] = []

        class _MockDaemon:
            has_full_kv_ckpt = True
            has_mtp = False
            has_attn_focus = True
            has_attn_focus_v2 = True
            n_fa_layers = 8
            _sys_slots = (0, 1, 2, 3)
            _turn_slots = (4, 5, 6, 7)

            def __init__(self) -> None:
                self.active_tokens: List[int] = []
                self.checkpoints: Dict[int, Tuple[int, ...]] = {}
                self.checkpoint_focus: Dict[int, Tuple[bytes, int]] = {}
                self._slot_lru: "rs.collections.OrderedDict[int, int]" = rs.collections.OrderedDict()

            def _main_sys_slots(self) -> Tuple[int, ...]:
                return (0, 1)

            def _aux_sys_slots(self) -> Tuple[int, ...]:
                return (2, 3)

            def _pick_lru_slot(self, pool: Tuple[int, ...]) -> int:
                for s in pool:
                    if s not in self.checkpoints:
                        return s
                return pool[0]

            def cmd_reset(self, clear_ckpts: bool = True) -> None:
                trace.append(("reset", clear_ckpts))

            def cmd_ckpt_restore(self, slot: int, pos: int) -> bool:
                trace.append(("restore", (slot, pos)))
                return True

            def cmd_ckpt_save(self, slot: int, toks: List[int], allowed_victims: Any = None) -> bool:
                self.checkpoints[slot] = tuple(toks)
                self._slot_lru[slot] = len(toks)
                self._slot_lru.move_to_end(slot)
                trace.append(("save", (slot, len(toks))))
                return True

            def cmd_set_attn_focus(self, *args: Any) -> bool:
                trace.append(("focus", len(args[0]) if (args and args[0]) else 0))
                return True

            def cmd_prefill(self, pos: int, toks: List[int], **kwargs: Any) -> float:
                trace.append(("prefill", (pos, len(toks))))
                return 1.0

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _MockDaemon()  # type: ignore[assignment]
        t1_ids = list(range(10, 130))  # 120 toks, sys_prefix_len=80
        sys_span = (4, 78, 1.0, 80)
        p_t1 = ([sys_span], 0xFC, 0, 0.0, 1024.0, 2.5)
        eng._prepare_prefix_and_prefill(
            t1_ids, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=p_t1, focus_enable_pos=80
        )
        eng._save_turn_checkpoint(t1_ids, focus_enable_pos=80, attn_focus_payload=p_t1)
        self.assertEqual(eng.daemon.checkpoint_focus[0], (b"", 0))
        self.assertEqual(eng.daemon.checkpoint_focus[4], (rs._serialize_attn_focus_wire(*p_t1), 80))

        # Turn 2: appends user/RAG span [125, 145) strictly AFTER hist_prefix_len=120!
        # Causal prefix tag at pos=120 MUST match slot 4 (100% _turn_slots cache hit!).
        t2_ids = t1_ids + list(range(500, 560))  # 180 toks
        p_t2_rag = ([sys_span, (125, 145, 1.2)], 0xFC, 0, 0.0, 1024.0, 2.5)
        trace.clear()
        cached2, _ = eng._prepare_prefix_and_prefill(
            t2_ids, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=p_t2_rag, focus_enable_pos=80
        )
        self.assertEqual(cached2, 120)
        self.assertEqual(trace[0], ("restore", (4, 120)))
        self.assertEqual(trace[1], ("focus", 2))
        self.assertEqual(trace[2], ("prefill", (120, 60)))

        # Turn 3: appends an INNER span [90, 110) with min_q_pos=110 < 120 -> causally alters [110..120)!
        # MUST NOT restore slot 4; falls back to boost-invariant sys slot 0 at 80 tokens!
        p_t3_inner = ([sys_span, (90, 110, 1.2)], 0xFC, 0, 0.0, 1024.0, 2.5)
        trace.clear()
        cached3, _ = eng._prepare_prefix_and_prefill(
            t2_ids, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=p_t3_inner, focus_enable_pos=80
        )
        self.assertEqual(cached3, 80)
        self.assertEqual(trace[0], ("restore", (0, 80)))

        # Turn 4: NO sys boost, ONLY post-history RAG span [125, 145) -> hits unboosted turn slot at 120!
        eng._save_turn_checkpoint(t1_ids, focus_wire=b"", focus_enable_pos=1 << 62)
        unboosted_slot = next(
            sl for sl, toks in eng.daemon.checkpoints.items()
            if len(toks) == 120 and eng.daemon.checkpoint_focus.get(sl) == (b"", 0)
        )
        p_t4_rag_only = ([(125, 145, 1.2)], 0xFC, 0, 0.0, 1024.0, 2.5)
        trace.clear()
        cached4, _ = eng._prepare_prefix_and_prefill(
            t2_ids, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=p_t4_rag_only, focus_enable_pos=145
        )
        self.assertEqual(cached4, 120)
        self.assertEqual(trace[0], ("restore", (unboosted_slot, 120)))
        # Must split prefill at eff_enable_pos=145 (OFF on [120..145), ON on [145..180))!
        self.assertIn(("prefill", (120, 25)), trace)
        self.assertIn(("prefill", (145, 35)), trace)

        # Legacy !has_full_kv_ckpt mode: Turn 2 with post-pos RAG span still reuses Turn 1's live KV!
        eng.daemon.has_full_kv_ckpt = False
        eng.daemon.checkpoints = {1: tuple(t1_ids)}
        eng.daemon.checkpoint_focus = {1: (rs._serialize_attn_focus_wire(*p_t1), 80)}
        eng.daemon.active_tokens = list(t1_ids)
        eng.daemon.active_focus_wire = rs._serialize_attn_focus_wire(*p_t1)
        eng.daemon.active_focus_enable_pos = 80
        eng.daemon.active_focus_payload = p_t1
        trace.clear()
        cached_leg, _ = eng._prepare_prefix_and_prefill(
            t2_ids, sys_prefix_len=80, hist_prefix_len=120, attn_focus_payload=p_t2_rag, focus_enable_pos=80
        )
        self.assertEqual(cached_leg, 120)
        self.assertEqual(trace[0], ("restore", (1, 120)))

    def test_p2_6_semaphore_backpressure_503_before_prep_and_sse_release(self) -> None:
        from fastapi.testclient import TestClient

        started_ev = threading.Event()
        release_ev = threading.Event()
        encode_calls = 0

        class _StubProc:
            def poll(self) -> Optional[int]:
                return None

        class _StubDaemon:
            proc = _StubProc()
            lock = threading.Lock()
            has_mtp = False
            has_dflash = False
            has_cpu_embd = False
            has_cpu_moe = False
            has_full_kv_ckpt = True
            has_trunk_k3 = False
            has_attn_focus = False
            n_fa_layers = 8
            kv_mode = "q8_0"
            pp_mode = "auto"
            max_ctx_toks = 4096
            n_vocab = 256
            mtp_k = 1
            use_fr_spec = False

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _StubDaemon()  # type: ignore[assignment]
        eng.model_id = "test-model"
        eng.xml_style = "qwen35"
        eng.tool_call_start_id = None
        eng.tool_call_end_id = None
        eng.think_start_id = None
        eng.think_end_id = None
        eng._phrase_rules_lock = threading.Lock()
        eng._phrase_rules_path = None
        eng._phrase_rules = rs.normalize_phrase_rules(None)
        eng._phrase_rules_last_error = None

        def _count_encode(prompt_text: str, s_cut: int, h_cut: int) -> Tuple[List[int], int, int]:
            nonlocal encode_calls
            encode_calls += 1
            return [1, 2, 3, 4], 0, 0

        def _gated_gen(**kwargs: Any) -> Any:
            started_ev.set()
            release_ev.wait(timeout=5.0)
            yield {"type": "delta", "text": "done"}
            yield {
                "type": "done",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 4, "cached_tokens": 0, "completion_tokens": 1, "total_tokens": 5},
                "timings": {},
            }

        eng._encode_prompt_with_cuts = _count_encode  # type: ignore[method-assign]
        eng._resolve_attn_focus = lambda **kw: (None, 1 << 62)  # type: ignore[method-assign]
        eng.generate_stream = _gated_gen  # type: ignore[method-assign]

        # Bounded queue of 1 + short 50ms wait -> 2nd concurrent request gets 503 + Retry-After BEFORE encode!
        app = rs.create_app(eng, max_queued_requests=1, queue_timeout_sec=0.05)

        async def _run_concurrent_check() -> None:
            import httpx
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                t1 = asyncio.create_task(
                    ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "req1"}]})
                )
                while not started_ev.is_set():
                    await asyncio.sleep(0.01)
                self.assertEqual(encode_calls, 1)
                r2 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "req2"}]})
                self.assertEqual(r2.status_code, 503)
                self.assertEqual(r2.headers.get("retry-after"), "1")
                self.assertEqual(r2.json()["error"]["type"], "overloaded_error")
                # Backpressure fired BEFORE _prep_prompt_and_grammar (encode_calls stays 1!)
                self.assertEqual(encode_calls, 1)
                release_ev.set()
                r1 = await t1
                self.assertEqual(r1.status_code, 200)
                # After req1 finishes, semaphore is released -> req3 + SSE req4 succeed!
                r3 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "req3"}]})
                self.assertEqual(r3.status_code, 200)
                r4 = await ac.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "req4"}], "stream": True},
                )
                self.assertEqual(r4.status_code, 200)
                self.assertIn("data: [DONE]", r4.text)
                # Verify SSE released semaphore by sending one more request cleanly
                r5 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "req5"}]})
                self.assertEqual(r5.status_code, 200)

        asyncio.run(_run_concurrent_check())

        # Quick TestClient sanity check on /health exposing max_queued_requests
        client = TestClient(app)
        rh = client.get("/health")
        self.assertEqual(rh.status_code, 200)
        self.assertEqual(rh.json()["max_queued_requests"], 1)

    def test_p2_6_daemon_crash_auto_restart_clears_state_and_rate_limits(self) -> None:
        from fastapi.testclient import TestClient

        class _FakeProc:
            def __init__(self, rc: Optional[int]) -> None:
                self._rc = rc
            def poll(self) -> Optional[int]:
                return self._rc
            def kill(self) -> None:
                self._rc = -9
            def wait(self, timeout: float = 1.0) -> int:
                return int(self._rc or 0)

        d = object.__new__(rs.RDNADaemonClient)
        d.lock = threading.Lock()
        d.cpu_embd = False
        d.dflash_path = None
        d.kv_mode = "q8_0"
        d.pp_mode = "auto"
        d.mtp_k = 3
        d.use_fr_spec = False
        d._spawn_cmd = ["rdna9070.exe", "--daemon"]
        d._spawn_env = {}
        d._win32_job_handle = None
        d._in = None  # type: ignore[assignment]
        d._out = None  # type: ignore[assignment]
        d.max_restarts_per_window = 2
        d.restart_window_sec = 60.0
        d._restart_times = rs.collections.deque()
        d.restart_count = 0
        d.active_tokens = [1, 2, 3]
        d.checkpoints = {0: (1, 2), 4: (1, 2, 3)}
        d.checkpoint_focus = {0: (b"", 0), 4: (b"wire", 2)}
        d._slot_lru = rs.collections.OrderedDict([(0, 100), (4, 200)])
        d._last_attn_focus_wire = b"wire"
        d.active_focus_wire = b"wire"
        d.active_focus_enable_pos = 2
        d.active_focus_payload = ([(0, 2, 1.0)], 1, 0, 0.0, 1024.0, 2.5)
        d.proc = _FakeProc(rc=-1073741819)  # Simulate GPU daemon crash!

        spawn_count = 0

        def _fake_spawn() -> None:
            nonlocal spawn_count
            spawn_count += 1
            d.proc = _FakeProc(rc=None)  # Newly spawned healthy process!

        def _fake_info() -> Dict[str, Any]:
            return {
                "n_vocab": 256, "n_embd": 64, "n_layer": 4,
                "eos_id": 2, "eot_id": 3, "has_mtp": 0, "kv_mode": 0,
                "max_ctx_toks": 4096, "gdn_snap_bytes": 0, "caps": 1 | 4 | 128 | 256 | 512,
                "has_full_kv_ckpt": True, "has_trunk_k3": False, "has_ckpt_drop": True,
                "has_cpu_embd": False, "has_dflash": False, "has_cpu_moe": False,
                "moe_dynamic_cache": False, "has_attn_focus": True, "has_attn_focus_v2": True,
                "has_burst_decode": True, "has_burst_mtp3": False, "n_fa_layers": 4,
            }

        d._spawn_process = _fake_spawn  # type: ignore[method-assign]
        d.cmd_info = _fake_info  # type: ignore[method-assign]
        d._apply_info(_fake_info())

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = d
        eng.model_id = "test-model"
        eng.xml_style = "qwen35"
        eng.tool_call_start_id = None
        eng.tool_call_end_id = None
        eng.think_start_id = None
        eng.think_end_id = None
        eng._active_draft_tiles_sig = (1, 2, 3)
        eng._phrase_rules_lock = threading.Lock()
        eng._phrase_rules_path = None
        eng._phrase_rules = rs.normalize_phrase_rules(None)
        eng._phrase_rules_last_error = None
        eng._encode_prompt_with_cuts = lambda t, s, h: ([1, 2, 3], 0, 0)  # type: ignore[method-assign]
        eng._resolve_attn_focus = lambda **kw: (None, 1 << 62)  # type: ignore[method-assign]

        def _ok_gen(**kw: Any) -> Any:
            yield {"type": "delta", "text": "recovered"}
            yield {"type": "done", "finish_reason": "stop", "usage": {}, "timings": {}}

        eng.generate_stream = _ok_gen  # type: ignore[method-assign]

        app = rs.create_app(eng)
        client = TestClient(app)

        # 1st crash -> REST auto-recovers! Clears checkpoints, focus cache, FR-Spec tile sig, increments restart_count!
        r1 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["choices"][0]["message"]["content"], "recovered")
        self.assertEqual(spawn_count, 1)
        self.assertEqual(d.restart_count, 1)
        self.assertEqual(d.checkpoints, {})
        self.assertEqual(d.checkpoint_focus, {})
        self.assertEqual(len(d._slot_lru), 0)
        self.assertIsNone(d._last_attn_focus_wire)
        self.assertIsNone(d.active_focus_payload)
        self.assertIsNone(eng._active_draft_tiles_sig)

        # 2nd crash within window -> still recovers (2/2)
        d.proc = _FakeProc(rc=1)
        r2 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi2"}]})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(d.restart_count, 2)

        # 3rd crash within window -> rate limit exceeded -> returns HTTP 503 cleanly without looping!
        d.proc = _FakeProc(rc=1)
        r3 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi3"}]})
        self.assertEqual(r3.status_code, 503)
        self.assertEqual(d.restart_count, 2)
        self.assertEqual(spawn_count, 2)

    def test_opt2_cmd_info_v220_caps_and_burst_rpc_pack_unpack_and_generate(self) -> None:
        # 1) D_CMD_INFO v2.20.0 capability bits (bit8=attn_focus_v2, bit9=burst_decode, bit10=burst_mtp3)
        d = object.__new__(rs.RDNADaemonClient)
        caps = 1 | 2 | 4 | 128 | 256 | 512 | 1024
        info_frame = struct.pack("<8iQI4ii", 256, 64, 8, 2, 3, 1, 0, 4096, 1024, caps, 0, 0, 0, 0, 2)
        d._rpc = lambda op, pl=b"": info_frame  # type: ignore[method-assign]
        info = d.cmd_info()
        self.assertTrue(info["has_attn_focus_v2"])
        self.assertTrue(info["has_burst_decode"])
        self.assertTrue(info["has_burst_mtp3"])

        # 2) D_CMD_BURST_DECODE wire format (56B hdr + stops + hist) + unpack + error handling
        captured: List[Tuple[int, bytes]] = []
        d.n_vocab = 256

        def _rpc_burst(op: int, pl: bytes = b"") -> bytes:
            captured.append((op, pl))
            if op == rs.D_CMD_BURST_DECODE:
                return struct.pack("<4i", 3, 11, 12, 2)
            if op == rs.D_CMD_BURST_MTP3:
                # 2 steps: step0 acc1 (2 toks) + step1 acc1 (2 toks) -> steps=2, acc1=2, acc2=0, n_emit=4 (2+2+0)
                return struct.pack("<10i", 2, 2, 0, 40, 41, 4, 21, 22, 23, 24)
            raise AssertionError(f"Unexpected op {op}")

        d._rpc = _rpc_burst  # type: ignore[method-assign]
        sp = rs._pack_sampler(0.0)
        em_k1 = d.cmd_burst_decode(10, 5, 4, True, sp, stop_ids=[2, 3])
        self.assertEqual(em_k1, [11, 12, 2])
        op0, pl0 = captured[-1]
        self.assertEqual(op0, rs.D_CMD_BURST_DECODE)
        self.assertEqual(len(pl0), 56 + 8)
        self.assertEqual(struct.unpack("<iiBBBB", pl0[:12]), (10, 5, 4, 1, 2, 0))
        self.assertEqual(struct.unpack("<2i", pl0[56:64]), (2, 3))

        st_d, a1, a2, nd1, nd2, em_m3 = d.cmd_burst_mtp3(10, 21, 22, 5, 4, 12, sp, stop_ids=[2])
        self.assertEqual((st_d, a1, a2, nd1, nd2, em_m3), (2, 2, 0, 40, 41, [21, 22, 23, 24]))
        op1, pl1 = captured[-1]
        self.assertEqual(op1, rs.D_CMD_BURST_MTP3)
        self.assertEqual(len(pl1), 64 + 4)
        self.assertEqual(struct.unpack("<iiiiBBBB", pl1[:20]), (10, 21, 22, 5, 4, 12, 1, 0))
        self.assertEqual(struct.unpack("<i", pl1[64:68]), (2,))

        # Negative daemon error code (-4 MoE timeout) raises RuntimeError
        d._rpc = lambda op, pl=b"": struct.pack("<i", -4) if op == rs.D_CMD_BURST_DECODE else struct.pack("<6i", -4, 0, 0, -1, -1, 0)  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            d.cmd_burst_decode(10, 5, 4, True, sp)
        with self.assertRaises(RuntimeError):
            d.cmd_burst_mtp3(10, 21, 22, 5, 4, 12, sp)

        # [Slice A P2] Strict burst RPC response validation: trailing bytes, >max_steps, OOB token, bad MTP3 counters!
        for bad_k1_raw in (
            struct.pack("<5i", 3, 11, 12, 2, 99),          # extra trailing bytes
            struct.pack("<6i", 5, 11, 12, 13, 14, 15),     # n_emit=5 > max_steps=4
            struct.pack("<3i", 2, 11, 999),                # token 999 >= n_vocab(256)
            struct.pack("<3i", 2, -1, 12),                 # negative token
        ):
            d._rpc = (lambda raw: (lambda op, pl=b"": raw))(bad_k1_raw)  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                d.cmd_burst_decode(10, 5, 4, True, sp)

        for bad_m3_raw in (
            struct.pack("<10i", 2, 2, 1, 40, 41, 4, 21, 22, 23, 24),   # 2+2+1=5 != n_emit=4
            struct.pack("<9i", 2, 1, 2, 40, 41, 3, 21, 22, 23),        # acc2(2) > acc1(1)
            struct.pack("<10i", 2, 2, 0, 40, 41, 4, 21, 22, 23, 999),  # OOB emitted tok
            struct.pack("<10i", 2, 2, 0, 999, 41, 4, 21, 22, 23, 24),  # OOB next_d1
            struct.pack("<11i", 2, 2, 0, 40, 41, 4, 21, 22, 23, 24, 0),# extra trailing bytes
        ):
            d._rpc = (lambda raw: (lambda op, pl=b"": raw))(bad_m3_raw)  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                d.cmd_burst_mtp3(10, 21, 22, 5, 4, 12, sp)

        # 3) generate_stream burst K=1 and burst MTP3 produce exact tokens & stop cleanly on EOS!
        class _BurstDaemon:
            lock = threading.Lock()
            max_ctx_toks = 4096
            n_vocab = 64
            has_full_kv_ckpt = True
            has_attn_focus = False
            has_dflash = False
            has_trunk_k3 = False
            has_burst_decode = True
            has_burst_mtp3 = True
            burst_steps = 4
            mtp_k = 3
            use_fr_spec = False

            def __init__(self, has_mtp: bool, has_dflash: bool = False) -> None:
                self.has_mtp = has_mtp
                self.has_dflash = has_dflash
                self.active_tokens: List[int] = []
                self.checkpoints: Dict[int, Tuple[int, ...]] = {}
                self.checkpoint_focus: Dict[int, Tuple[bytes, int]] = {}
                self._slot_lru: "rs.collections.OrderedDict[int, int]" = rs.collections.OrderedDict()
                self._sys_slots = (0, 1, 2, 3)
                self._turn_slots = (4, 5, 6, 7)
                self._last_attn_focus_wire = None
                self.active_focus_wire = b""
                self.active_focus_enable_pos = 1 << 62
                self.active_focus_payload = None
                self.burst_k1_calls = 0
                self.burst_mtp3_calls = 0
                self.step_k1_calls = 0

            def _main_sys_slots(self) -> Tuple[int, ...]:
                return (0, 1)

            def _aux_sys_slots(self) -> Tuple[int, ...]:
                return (2, 3)

            def _pick_lru_slot(self, pool: Tuple[int, ...]) -> int:
                return pool[0]

            def cmd_reset(self, clear_ckpts: bool = True) -> None:
                pass

            def cmd_prefill(self, pos0: int, toks: List[int], **kw: Any) -> float:
                return 0.5

            def cmd_ckpt_save(self, slot: int, toks: List[int], allowed_victims: Any = None) -> bool:
                self.checkpoints[slot] = tuple(toks)
                return True

            def cmd_sample_last(self, *args: Any) -> int:
                return 10  # 'A'

            def cmd_step_k1(self, *args: Any) -> int:
                self.step_k1_calls += 1
                return (11, 12, 2)[min(2, self.step_k1_calls - 1)]

            def cmd_burst_decode(self, in_tok: int, pos0: int, max_steps: int, save_h: bool, sp: bytes, **kw: Any) -> List[int]:
                self.burst_k1_calls += 1
                # Emit 'B'(11), 'C'(12), EOS(2)
                return [11, 12, 2]

            def cmd_mtp3_init_draft(self, first_tok: int, mtp_pos: int, *args: Any) -> Tuple[int, int]:
                return 11, 12

            def cmd_burst_mtp3(self, cur_tok: int, d1: int, d2: int, trunk_pos: int, max_steps: int, max_toks_out: int, sp: bytes, **kw: Any) -> Tuple[int, int, int, int, int, List[int]]:
                self.burst_mtp3_calls += 1
                # 2 steps + 1 acc1 + 0 acc2 = 3 emitted tokens
                return 2, 1, 0, -1, -1, [11, 12, 2]

        for mode_mtp in (False, True):
            bd = _BurstDaemon(has_mtp=mode_mtp)
            eng = object.__new__(rs.RDNAInferenceEngine)
            eng.daemon = bd  # type: ignore[assignment]
            eng._fr_profiles = {}
            eng.xml_style = "qwen35"
            eng.default_stop_ids = {2}
            eng.special_set = {2}
            eng.id_to_bytes = [b""] * 64
            eng.id_to_bytes[10] = b"A"
            eng.id_to_bytes[11] = b"B"
            eng.id_to_bytes[12] = b"C"
            events = list(eng.generate_stream("hi", prompt_ids=[1, 2, 3], max_tokens=16, use_mtp=mode_mtp))
            text = "".join(e["text"] for e in events if e["type"] == "delta")
            done = [e for e in events if e["type"] == "done"][0]
            self.assertEqual(text, "ABC")
            self.assertEqual(done["finish_reason"], "stop")
            self.assertEqual(done["usage"]["completion_tokens"], 3)
            # Committed tokens: prompt [1,2,3] + [10(A), 11(B), 12(C)] (EOS 2 never fed!)
            self.assertEqual(bd.active_tokens, [1, 2, 3, 10, 11, 12])
            if mode_mtp:
                self.assertEqual(bd.burst_mtp3_calls, 1)
            else:
                self.assertEqual(bd.burst_k1_calls, 1)

        # [Slice A P1 #4] Even with use_mtp=False and has_burst_decode=True, has_dflash=True MUST NOT call cmd_burst_decode!
        bd_df = _BurstDaemon(has_mtp=False, has_dflash=True)
        eng_df = object.__new__(rs.RDNAInferenceEngine)
        eng_df.daemon = bd_df  # type: ignore[assignment]
        eng_df._fr_profiles = {}
        eng_df.xml_style = "qwen35"
        eng_df.default_stop_ids = {2}
        eng_df.special_set = {2}
        eng_df.id_to_bytes = [b""] * 64
        eng_df.id_to_bytes[10] = b"A"
        eng_df.id_to_bytes[11] = b"B"
        eng_df.id_to_bytes[12] = b"C"
        events_df = list(eng_df.generate_stream("hi", prompt_ids=[1, 2, 3], max_tokens=16, use_mtp=False))
        self.assertEqual("".join(e["text"] for e in events_df if e["type"] == "delta"), "ABC")
        self.assertEqual(bd_df.burst_k1_calls, 0)
        self.assertEqual(bd_df.step_k1_calls, 3)

    def test_slice_a_legacy_pasta_no_footer_contamination_full_and_legacy_kv(self) -> None:
        """[Slice A P1 #1] On legacy daemons (!has_attn_focus_v2), combining early_span=(10,20) with
        delayed sys_span=(4,78,boost,min_q=80) MUST NOT install sys_span while prefilling [20..80),
        preventing footer queries 78..79 from being boosted in BOTH full-KV and legacy-KV modes!"""
        for full_kv_mode in (True, False):
            trace: List[Tuple[str, Any]] = []

            class _LegacyPastaDaemon:
                has_full_kv_ckpt = full_kv_mode
                has_mtp = False
                has_attn_focus = True
                has_attn_focus_v2 = False  # Legacy v2.19.0 daemon (no caps & 256!)
                n_fa_layers = 8
                _sys_slots = (0, 1, 2, 3)
                _turn_slots = (4, 5, 6, 7)

                def __init__(self) -> None:
                    self.active_tokens: List[int] = []
                    self.checkpoints: Dict[int, Tuple[int, ...]] = {}
                    self.checkpoint_focus: Dict[int, Tuple[bytes, int]] = {}
                    self._slot_lru: "rs.collections.OrderedDict[int, int]" = rs.collections.OrderedDict()

                def _main_sys_slots(self) -> Tuple[int, ...]:
                    return (0, 1)

                def _aux_sys_slots(self) -> Tuple[int, ...]:
                    return (2, 3)

                def _pick_lru_slot(self, pool: Tuple[int, ...]) -> int:
                    for s in pool:
                        if s not in self.checkpoints:
                            return s
                    return pool[0]

                def cmd_reset(self, clear_ckpts: bool = True) -> None:
                    if clear_ckpts:
                        self.checkpoints.clear()
                        self.checkpoint_focus.clear()
                    trace.append(("reset", clear_ckpts))

                def cmd_ckpt_restore(self, slot: int, pos: int) -> bool:
                    trace.append(("restore", (slot, pos)))
                    return True

                def cmd_ckpt_save(self, slot: int, toks: List[int], allowed_victims: Any = None) -> bool:
                    self.checkpoints[slot] = tuple(toks)
                    self._slot_lru[slot] = len(toks)
                    self._slot_lru.move_to_end(slot)
                    trace.append(("save", (slot, len(toks))))
                    return True

                def cmd_set_attn_focus(self, *args: Any) -> bool:
                    spans_arg = tuple(args[0]) if (args and args[0]) else ()
                    trace.append(("focus", spans_arg))
                    return True

                def cmd_prefill(self, pos: int, toks: List[int], **kwargs: Any) -> float:
                    trace.append(("prefill", (pos, pos + len(toks))))
                    return 1.0

            eng = object.__new__(rs.RDNAInferenceEngine)
            eng.daemon = _LegacyPastaDaemon()  # type: ignore[assignment]
            t1_ids = list(range(10, 130))  # 120 tokens, sys_prefix_len=80
            early_span = (10, 20, 1.0)
            sys_span = (4, 78, 1.0, 80)  # footer tokens 78..79 MUST NOT be boosted!
            p_t1 = ([early_span, sys_span], 0xFC, 0, 0.0, 1024.0, 2.5)

            eng._prepare_prefix_and_prefill(
                t1_ids, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=p_t1, focus_enable_pos=20
            )
            # Exact segment trace:
            # [0..20) with focus OFF ()
            # [20..80) with ONLY early_span (NEVER sys_span -> footer 78..79 uncontaminated!)
            # save checkpoint at pos=80
            # [80..120) with BOTH early_span and sys_span!
            self.assertEqual(
                trace,
                [
                    ("reset", not full_kv_mode),
                    ("focus", ()),
                    ("prefill", (0, 20)),
                    ("focus", (early_span,)),
                    ("prefill", (20, 80)),
                    ("save", (0, 80)),
                    ("focus", (early_span, sys_span)),
                    ("prefill", (80, 120)),
                ],
                f"Legacy PASTA segment isolation failed (full_kv={full_kv_mode})",
            )

            # Turn 2: same prefix [0..80), ONLY early_span (no sys_span), new user suffix ->
            # MUST cleanly reuse uncontaminated pos=80 checkpoint in BOTH full-KV and legacy-KV modes!
            t2_ids = t1_ids[:80] + list(range(600, 640))
            p_t2_early_only = ([early_span], 0xFC, 0, 0.0, 1024.0, 2.5)
            trace.clear()
            cached2, _ = eng._prepare_prefix_and_prefill(
                t2_ids, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=p_t2_early_only, focus_enable_pos=20
            )
            self.assertEqual(cached2, 80, f"Expected clean pos=80 hit (full_kv={full_kv_mode})")
            self.assertEqual(trace[0], ("restore", (0, 80)))

            # Turn 3: same prefix [0..80), but sys_span WITHOUT footer guard (min_q_pos=78) ->
            # MUST MISS pos=80 checkpoint because 78..79 WERE unboosted in slot 0!
            p_t3_unguarded = ([early_span, (4, 78, 1.0, 78)], 0xFC, 0, 0.0, 1024.0, 2.5)
            trace.clear()
            cached3, _ = eng._prepare_prefix_and_prefill(
                t2_ids, sys_prefix_len=80, hist_prefix_len=0, attn_focus_payload=p_t3_unguarded, focus_enable_pos=20
            )
            self.assertEqual(cached3, 0, f"Unguarded min_q=78 must NOT reuse guarded pos=80 slot (full_kv={full_kv_mode})")

    def test_slice_a_sse_permit_no_leak_on_start_disconnect_and_held_until_worker_exits(self) -> None:
        """[Slice A P1 #5] Verify BOTH:
        (a) Disconnect during ASGI http.response.start (before generator iteration) does NOT leak permit;
        (b) Cancelling SSE or non-streaming request while worker thread is blocked on daemon.lock keeps
            permit held until the worker thread actually exits (zero background thread accumulation)!"""
        import httpx

        in_worker_ev = threading.Event()
        release_worker_ev = threading.Event()
        worker_exited_ev = threading.Event()
        block_next_request = [False]

        class _StubProc:
            def poll(self) -> Optional[int]:
                return None

        class _StubDaemon:
            proc = _StubProc()
            lock = threading.Lock()
            has_mtp = False
            has_dflash = False
            has_cpu_embd = False
            has_cpu_moe = False
            has_full_kv_ckpt = True
            has_trunk_k3 = False
            has_attn_focus = False
            n_fa_layers = 8
            kv_mode = "q8_0"
            pp_mode = "auto"
            max_ctx_toks = 4096
            n_vocab = 256
            mtp_k = 1
            use_fr_spec = False

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _StubDaemon()  # type: ignore[assignment]
        eng.model_id = "test-model"
        eng.xml_style = "qwen35"
        eng.tool_call_start_id = None
        eng.tool_call_end_id = None
        eng.think_start_id = None
        eng.think_end_id = None
        eng._phrase_rules_lock = threading.Lock()
        eng._phrase_rules_path = None
        eng._phrase_rules = rs.normalize_phrase_rules(None)
        eng._phrase_rules_last_error = None
        eng._encode_prompt_with_cuts = lambda t, s, h: ([1, 2, 3, 4], 0, 0)  # type: ignore[method-assign]
        eng._resolve_attn_focus = lambda **kw: (None, 1 << 62)  # type: ignore[method-assign]

        def _gen(**kwargs: Any) -> Any:
            if block_next_request[0]:
                in_worker_ev.set()
                try:
                    release_worker_ev.wait(timeout=5.0)
                finally:
                    worker_exited_ev.set()
            yield {"type": "delta", "text": "ok"}
            yield {"type": "done", "finish_reason": "stop", "usage": {}, "timings": {}}

        eng.generate_stream = _gen  # type: ignore[method-assign]
        app = rs.create_app(eng, max_queued_requests=1, queue_timeout_sec=0.05)

        async def _run_asgi_checks() -> None:
            # (a) Direct ASGI call failing during http.response.start BEFORE generator iteration!
            req_body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode("utf-8")
            body_sent = False

            async def _recv() -> Dict[str, Any]:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": req_body, "more_body": False}
                return {"type": "http.disconnect"}

            async def _failing_send(msg: Dict[str, Any]) -> None:
                if msg.get("type") == "http.response.start":
                    raise RuntimeError("client disconnected during response start")

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8080),
            }
            with self.assertRaises(RuntimeError):
                await app(scope, _recv, _failing_send)

            # Immediately send a normal request with max_queued_requests=1 -> MUST succeed (200 OK, zero leak!)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                r_ok = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "after"}]})
                self.assertEqual(r_ok.status_code, 200)

                # (b) Cancel BOTH SSE and non-streaming requests while worker thread is blocked!
                for is_stream_mode in (True, False):
                    in_worker_ev.clear()
                    release_worker_ev.clear()
                    worker_exited_ev.clear()
                    block_next_request[0] = True

                    t_blocked = asyncio.create_task(
                        ac.post(
                            "/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": "stuck"}], "stream": is_stream_mode},
                        )
                    )
                    while not in_worker_ev.is_set():
                        await asyncio.sleep(0.01)

                    # Cancel client request while worker thread is STILL blocked!
                    t_blocked.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t_blocked
                    await asyncio.sleep(0.02)

                    # Permit MUST STILL BE HELD because worker thread has NOT exited yet!
                    r_busy = await ac.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "probe"}]},
                    )
                    self.assertEqual(
                        r_busy.status_code,
                        503,
                        f"Permit released prematurely while worker still alive (stream={is_stream_mode})",
                    )

                    # Unblock worker -> once worker exits, permit is released cleanly!
                    block_next_request[0] = False
                    release_worker_ev.set()
                    while not worker_exited_ev.is_set():
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.02)

                    r_after = await ac.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "recovered"}]},
                    )
                    self.assertEqual(
                        r_after.status_code,
                        200,
                        f"Permit failed to release after worker exited (stream={is_stream_mode})",
                    )

        asyncio.run(_run_asgi_checks())

    def test_slice_a_respawn_handshake_timeout_kills_hung_child(self) -> None:
        """[Slice A P2] ensure_alive_or_restart enforces respawn_info_timeout_sec and kills hung child."""
        killed = [False]
        unblock_info = threading.Event()

        class _HungProc:
            def __init__(self, rc: Optional[int]) -> None:
                self._rc = rc
            def poll(self) -> Optional[int]:
                return self._rc
            def kill(self) -> None:
                killed[0] = True
                self._rc = -9
                unblock_info.set()
            def wait(self, timeout: float = 1.0) -> int:
                return int(self._rc or 0)

        d = object.__new__(rs.RDNADaemonClient)
        d.lock = threading.Lock()
        d._spawn_cmd = ["rdna9070.exe", "--daemon"]
        d._spawn_env = {}
        d._win32_job_handle = None
        d._in = None  # type: ignore[assignment]
        d._out = None  # type: ignore[assignment]
        d.max_restarts_per_window = 2
        d.restart_window_sec = 60.0
        d.respawn_info_timeout_sec = 0.05
        d._restart_times = rs.collections.deque()
        d.restart_count = 0
        d.active_tokens = []
        d.checkpoints = {}
        d.checkpoint_focus = {}
        d._slot_lru = rs.collections.OrderedDict()
        d._last_attn_focus_wire = None
        d.active_focus_wire = b""
        d.active_focus_enable_pos = 1 << 62
        d.active_focus_payload = None
        d.proc = _HungProc(rc=1)

        def _spawn_hung() -> None:
            d.proc = _HungProc(rc=None)

        def _hung_info() -> Dict[str, Any]:
            unblock_info.wait(timeout=5.0)
            raise RuntimeError("pipe closed after kill")

        d._spawn_process = _spawn_hung  # type: ignore[method-assign]
        d.cmd_info = _hung_info  # type: ignore[method-assign]

        t0 = rs.time.monotonic()
        ok = d.ensure_alive_or_restart()
        elapsed = rs.time.monotonic() - t0
        self.assertFalse(ok)
        self.assertTrue(killed[0])
        self.assertLess(elapsed, 1.5)
        self.assertEqual(d.restart_count, 0)

    def test_slice_a_queued_cancel_no_leak_and_prep_recovery_cancel_holds_permit(self) -> None:
        """[Slice A final 2 P1s] Verify BOTH:
        (a) Cancelling a queued non-streaming job (before ThreadPoolExecutor starts it) releases permit immediately -> 200 OK;
        (b) Cancelling while blocked in _prep_prompt_and_grammar OR ensure_alive_or_restart keeps permit held
            until the worker thread actually exits (zero premature release & zero unretrieved Future exceptions)!"""
        import concurrent.futures
        import httpx

        class _StubProc:
            def __init__(self, rc: Optional[int] = None) -> None:
                self._rc = rc
            def poll(self) -> Optional[int]:
                return self._rc

        class _StubDaemon:
            def __init__(self) -> None:
                self.proc = _StubProc(None)
                self.lock = threading.Lock()
                self.has_mtp = False
                self.has_dflash = False
                self.has_cpu_embd = False
                self.has_cpu_moe = False
                self.has_full_kv_ckpt = True
                self.has_trunk_k3 = False
                self.has_attn_focus = False
                self.n_fa_layers = 8
                self.kv_mode = "q8_0"
                self.pp_mode = "auto"
                self.max_ctx_toks = 4096
                self.n_vocab = 256
                self.mtp_k = 1
                self.use_fr_spec = False

            def ensure_alive_or_restart(self) -> bool:
                return True

        eng = object.__new__(rs.RDNAInferenceEngine)
        eng.daemon = _StubDaemon()  # type: ignore[assignment]
        eng.model_id = "test-model"
        eng.xml_style = "qwen35"
        eng.tool_call_start_id = None
        eng.tool_call_end_id = None
        eng.think_start_id = None
        eng.think_end_id = None
        eng._active_draft_tiles_sig = None
        eng._phrase_rules_lock = threading.Lock()
        eng._phrase_rules_path = None
        eng._phrase_rules = rs.normalize_phrase_rules(None)
        eng._phrase_rules_last_error = None
        eng._resolve_attn_focus = lambda **kw: (None, 1 << 62)  # type: ignore[method-assign]

        prep_entered = threading.Event()
        prep_release = threading.Event()
        prep_exited = threading.Event()
        block_prep = [False]

        rec_entered = threading.Event()
        rec_release = threading.Event()
        rec_exited = threading.Event()
        block_rec = [False]

        gen_runs = [0]

        def _encode(prompt_text: str, s_cut: int, h_cut: int) -> Tuple[List[int], int, int]:
            if block_prep[0]:
                prep_entered.set()
                try:
                    prep_release.wait(timeout=5.0)
                finally:
                    prep_exited.set()
            return [1, 2, 3, 4], 0, 0

        def _recover() -> bool:
            if block_rec[0]:
                rec_entered.set()
                try:
                    rec_release.wait(timeout=5.0)
                finally:
                    eng.daemon.proc = _StubProc(None)  # type: ignore[assignment]
                    rec_exited.set()
            return True

        def _gen(**kwargs: Any) -> Any:
            gen_runs[0] += 1
            yield {"type": "delta", "text": "ok"}
            yield {"type": "done", "finish_reason": "stop", "usage": {}, "timings": {}}

        eng._encode_prompt_with_cuts = _encode  # type: ignore[method-assign]
        eng.daemon.ensure_alive_or_restart = _recover  # type: ignore[method-assign]
        eng.generate_stream = _gen  # type: ignore[method-assign]

        app = rs.create_app(eng, max_queued_requests=1, queue_timeout_sec=0.05)

        async def _run() -> None:
            loop = asyncio.get_running_loop()
            # (a) Force non-streaming run_sync() to sit QUEUED behind a 1-thread executor blocker, then cancel!
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as tiny_exec:
                loop.set_default_executor(tiny_exec)
                exec_held = threading.Event()
                exec_free = threading.Event()

                def _blocker() -> None:
                    exec_held.set()
                    exec_free.wait(timeout=5.0)

                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                    # First let prep finish on a fast path, then saturate the 1-thread executor right before run_sync?
                    # Even simpler: saturate the 1-thread executor before request so _prep_prompt_and_grammar itself
                    # is queued AND also test run_sync queued via a hook inside _encode!
                    queued_blocker_fut: List[concurrent.futures.Future] = []

                    def _encode_then_jam(prompt_text: str, s_cut: int, h_cut: int) -> Tuple[List[int], int, int]:
                        # Schedule a blocker immediately after _prep returns, jamming tiny_exec before run_sync starts!
                        queued_blocker_fut.append(tiny_exec.submit(_blocker))
                        return [1, 2, 3, 4], 0, 0

                    eng._encode_prompt_with_cuts = _encode_then_jam  # type: ignore[method-assign]
                    t_queued = asyncio.create_task(
                        ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "queued"}]})
                    )
                    while not exec_held.is_set():
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.02)  # run_sync() is now queued in tiny_exec behind _blocker!
                    t_queued.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t_queued

                    # Release tiny_exec blocker & switch back to normal _encode; queued run_sync MUST NOT have run AND permit MUST NOT leak!
                    eng._encode_prompt_with_cuts = _encode  # type: ignore[method-assign]
                    exec_free.set()
                    queued_blocker_fut[0].result(timeout=5.0)
                    await asyncio.sleep(0.02)
                    self.assertEqual(gen_runs[0], 0, "Cancelled queued run_sync should have been skipped cleanly")

                    r_ok = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ok"}]})
                    self.assertEqual(r_ok.status_code, 200, "Permit leaked after queued non-streaming cancel!")
                    self.assertEqual(gen_runs[0], 1)

            # Reset default executor to normal multi-worker pool for part (b)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool4:
                loop.set_default_executor(pool4)
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                    # (b1) Cancel while blocked in _prep_prompt_and_grammar -> permit stays held until prep exits!
                    prep_entered.clear(); prep_release.clear(); prep_exited.clear()
                    block_prep[0] = True
                    t_prep = asyncio.create_task(
                        ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "slow-prep"}]})
                    )
                    while not prep_entered.is_set():
                        await asyncio.sleep(0.01)
                    t_prep.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t_prep
                    await asyncio.sleep(0.02)

                    r_busy1 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "probe1"}]})
                    self.assertEqual(r_busy1.status_code, 503, "Permit released prematurely while _prep worker still alive!")
                    block_prep[0] = False
                    prep_release.set()
                    while not prep_exited.is_set():
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.02)
                    r_ok1 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ok1"}]})
                    self.assertEqual(r_ok1.status_code, 200)

                    # (b2) Cancel while blocked in _try_recover_daemon -> permit stays held until recovery exits!
                    rec_entered.clear(); rec_release.clear(); rec_exited.clear()
                    eng.daemon.proc = _StubProc(1)  # type: ignore[assignment]
                    block_rec[0] = True
                    t_rec = asyncio.create_task(
                        ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "slow-rec"}]})
                    )
                    while not rec_entered.is_set():
                        await asyncio.sleep(0.01)
                    t_rec.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t_rec
                    await asyncio.sleep(0.02)

                    r_busy2 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "probe2"}]})
                    self.assertEqual(r_busy2.status_code, 503, "Permit released prematurely while recovery worker still alive!")
                    block_rec[0] = False
                    rec_release.set()
                    while not rec_exited.is_set():
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.02)
                    r_ok2 = await ac.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ok2"}]})
                    self.assertEqual(r_ok2.status_code, 200)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
