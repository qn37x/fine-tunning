"""Unit tests for Orbitoa/Qwen3.5 contracts, tool specs, prompts, and gap scenarios."""

import hashlib
import json
import unittest

from dataset_gen import (
    BATCH_VISION_SYSTEM_PROMPT,
    COLOR_PALETTE,
    GAP_SCENARIOS,
    MODEL_PROFILE,
    TOOL_ALLOWED_ARGS,
    TOOL_ERROR_MESSAGES,
    TOOL_REQUIRED_ARGS,
    TOOL_SPECS,
    TOOL_SPECS_BY_NAME,
    VALID_PRIORITIES,
    VALID_SCOPES,
    VALID_SECTIONS,
    WORKSPACE_OPS,
    build_batch_extraction_prompt,
    build_consolidated_vision_prompt,
    get_generation_json_schema,
    get_system_prompt,
)
from dataset_gen.contracts import (
    CANONICAL_READ_ORDER,
    CANONICAL_READ_RANK,
    READ_ORDER_RULE,
    _op_spec,
)


class ModelProfileTests(unittest.TestCase):
    def test_qwen35_model_profile_values(self) -> None:
        self.assertEqual(MODEL_PROFILE["compact"], "mlx-community/Qwen3.5-2B-4bit")
        self.assertEqual(MODEL_PROFILE["pro"], "mlx-community/Qwen3.5-4B-4bit")
        self.assertEqual(MODEL_PROFILE["modality"], "vlm")
        self.assertEqual(MODEL_PROFILE["max_images"], 12)
        self.assertEqual(MODEL_PROFILE["batch_image_threshold"], 4)
        self.assertEqual(MODEL_PROFILE["max_images_per_batch"], 2)
        self.assertEqual(MODEL_PROFILE["batch_image_long_edge"], 512)
        self.assertEqual(MODEL_PROFILE["default_image_max_dim"], 1024)
        self.assertAlmostEqual(MODEL_PROFILE["default_jpeg_quality"], 0.82)
        self.assertEqual(
            MODEL_PROFILE["default_media_prompt"],
            "Analyze this content and organize the tasks using the available tools.",
        )
        self.assertEqual(list(MODEL_PROFILE["extra_eos_tokens"]), ["<|im_end|>"])


class ToolSpecsTests(unittest.TestCase):
    EXPECTED_ORDER = [
        "get_workspace_snapshot",
        "propose_workspace_changes",
        "create_task",
        "add_subtasks_to_task",
        "list_today_tasks",
        "create_action_plan",
        "list_calendar_events",
        "propose_calendar_changes",
        "get_weather",
    ]

    def test_exact_six_tool_specs_and_no_returns_field(self) -> None:
        self.assertEqual(len(TOOL_SPECS), 9)
        names = [spec["function"]["name"] for spec in TOOL_SPECS]
        self.assertEqual(names, self.EXPECTED_ORDER)

        for spec in TOOL_SPECS:
            self.assertEqual(spec["type"], "function")
            fn = spec["function"]
            self.assertNotIn("returns", spec)
            self.assertNotIn("returns", fn)
            self.assertIsInstance(fn["description"], str)
            self.assertTrue(fn["description"])
            params = fn["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertIsInstance(params["properties"], dict)

    def test_tool_specs_parameters_and_required_match_catalog(self) -> None:
        self.assertEqual(set(TOOL_SPECS_BY_NAME.keys()), set(self.EXPECTED_ORDER))

        get_ws = TOOL_SPECS_BY_NAME["get_workspace_snapshot"]["function"]
        self.assertEqual(
            get_ws["description"],
            "Reads existing lists (L1, L2...) and tasks (T1, T2...) before editing, moving, or organizing.",
        )
        get_ws_params = get_ws["parameters"]
        self.assertEqual(set(get_ws_params["properties"].keys()), {"scope"})
        self.assertEqual(get_ws_params["properties"]["scope"]["type"], "string")
        self.assertEqual(
            get_ws_params["properties"]["scope"]["description"],
            "Optional filter: active, all, today, or inbox.",
        )
        self.assertNotIn("required", get_ws_params)

        propose_ws = TOOL_SPECS_BY_NAME["propose_workspace_changes"]["function"]
        self.assertEqual(
            propose_ws["description"],
            "Proposes an atomic batch of in-place list and task edits for 1-tap user confirmation.",
        )
        propose_ws_params = propose_ws["parameters"]
        self.assertEqual(set(propose_ws_params["properties"].keys()), {"planTitle", "operations_json"})
        self.assertEqual(propose_ws_params["properties"]["planTitle"]["type"], "string")
        self.assertEqual(propose_ws_params["properties"]["operations_json"]["type"], "string")
        self.assertEqual(propose_ws_params["required"], ["planTitle", "operations_json"])

        create_task = TOOL_SPECS_BY_NAME["create_task"]["function"]
        self.assertEqual(
            create_task["description"],
            "Creates a new task with emoji, color hex, duration, optional ISO start time, and subtasks.",
        )
        create_task_params = create_task["parameters"]
        self.assertEqual(
            set(create_task_params["properties"].keys()),
            {"title", "emoji", "colorHex", "durationMinutes", "scheduledStartISO", "subtasks"},
        )
        self.assertEqual(create_task_params["properties"]["title"]["type"], "string")
        self.assertEqual(create_task_params["properties"]["emoji"]["type"], "string")
        self.assertEqual(create_task_params["properties"]["colorHex"]["type"], "string")
        self.assertEqual(
            create_task_params["properties"]["colorHex"]["description"],
            "Hex color code such as #FFF8E7 or #D6ECFF.",
        )
        self.assertEqual(create_task_params["properties"]["durationMinutes"]["type"], "integer")
        self.assertEqual(create_task_params["properties"]["scheduledStartISO"]["type"], "string")
        self.assertEqual(create_task_params["properties"]["subtasks"]["type"], "array")
        self.assertEqual(create_task_params["properties"]["subtasks"]["items"], {"type": "string"})
        self.assertEqual(create_task_params["required"], ["title"])

        add_sub = TOOL_SPECS_BY_NAME["add_subtasks_to_task"]["function"]
        self.assertEqual(
            add_sub["description"],
            "Appends actionable steps as subtasks to an existing task.",
        )
        add_sub_params = add_sub["parameters"]
        self.assertEqual(set(add_sub_params["properties"].keys()), {"taskId", "steps"})
        self.assertEqual(add_sub_params["properties"]["taskId"]["type"], "string")
        self.assertEqual(add_sub_params["properties"]["steps"]["type"], "array")
        self.assertEqual(add_sub_params["properties"]["steps"]["items"], {"type": "string"})
        self.assertEqual(add_sub_params["required"], ["taskId", "steps"])

        list_today = TOOL_SPECS_BY_NAME["list_today_tasks"]["function"]
        self.assertEqual(
            list_today["description"],
            "Returns today's tasks and time blocks (or a requested ISO date range) to prevent scheduling overlaps.",
        )
        list_today_params = list_today["parameters"]
        self.assertEqual(set(list_today_params["properties"].keys()), {"startISO", "endISO"})
        self.assertNotIn("required", list_today_params)

        list_cal = TOOL_SPECS_BY_NAME["list_calendar_events"]["function"]
        self.assertEqual(
            set(list_cal["parameters"]["properties"].keys()),
            {"startISO", "endISO", "provider", "calendarId"},
        )
        self.assertNotIn("required", list_cal["parameters"])

        propose_cal = TOOL_SPECS_BY_NAME["propose_calendar_changes"]["function"]
        self.assertEqual(set(propose_cal["parameters"]["properties"].keys()), {"planTitle", "operations_json"})
        self.assertEqual(propose_cal["parameters"]["required"], ["planTitle", "operations_json"])

        weather = TOOL_SPECS_BY_NAME["get_weather"]["function"]
        self.assertEqual(set(weather["parameters"]["properties"].keys()), {"location", "startISO", "endISO"})
        self.assertNotIn("required", weather["parameters"])

        action_plan = TOOL_SPECS_BY_NAME["create_action_plan"]["function"]
        self.assertEqual(
            action_plan["description"],
            "Proposes a structured multi-task plan with main tasks, priorities, and subtasks for confirmation.",
        )
        action_plan_params = action_plan["parameters"]
        self.assertEqual(set(action_plan_params["properties"].keys()), {"planTitle", "tasksJSON"})
        self.assertEqual(action_plan_params["properties"]["planTitle"]["type"], "string")
        self.assertEqual(action_plan_params["properties"]["tasksJSON"]["type"], "string")
        self.assertEqual(action_plan_params["required"], ["planTitle", "tasksJSON"])

    def test_required_and_allowed_args_maps(self) -> None:
        self.assertEqual(set(TOOL_REQUIRED_ARGS.keys()), set(self.EXPECTED_ORDER))
        self.assertEqual(set(TOOL_ALLOWED_ARGS.keys()), set(self.EXPECTED_ORDER))

        self.assertEqual(set(TOOL_REQUIRED_ARGS["get_workspace_snapshot"]), set())
        self.assertEqual(set(TOOL_ALLOWED_ARGS["get_workspace_snapshot"]), {"scope"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["propose_workspace_changes"]), {"planTitle", "operations_json"})
        self.assertEqual(set(TOOL_ALLOWED_ARGS["propose_workspace_changes"]), {"planTitle", "operations_json"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["create_task"]), {"title"})
        self.assertEqual(
            set(TOOL_ALLOWED_ARGS["create_task"]),
            {"title", "emoji", "colorHex", "durationMinutes", "scheduledStartISO", "subtasks"},
        )

        self.assertEqual(set(TOOL_REQUIRED_ARGS["add_subtasks_to_task"]), {"taskId", "steps"})
        self.assertEqual(set(TOOL_ALLOWED_ARGS["add_subtasks_to_task"]), {"taskId", "steps"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["list_today_tasks"]), set())
        self.assertEqual(set(TOOL_ALLOWED_ARGS["list_today_tasks"]), {"startISO", "endISO"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["list_calendar_events"]), set())
        self.assertEqual(set(TOOL_ALLOWED_ARGS["list_calendar_events"]), {"startISO", "endISO", "provider", "calendarId"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["propose_calendar_changes"]), {"planTitle", "operations_json"})
        self.assertEqual(set(TOOL_ALLOWED_ARGS["propose_calendar_changes"]), {"planTitle", "operations_json"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["get_weather"]), set())
        self.assertEqual(set(TOOL_ALLOWED_ARGS["get_weather"]), {"location", "startISO", "endISO"})

        self.assertEqual(set(TOOL_REQUIRED_ARGS["create_action_plan"]), {"planTitle", "tasksJSON"})
        self.assertEqual(set(TOOL_ALLOWED_ARGS["create_action_plan"]), {"planTitle", "tasksJSON"})


class WorkspaceOpsTests(unittest.TestCase):
    EXPECTED_OPS = {
        "create_list",
        "update_list",
        "delete_list",
        "create_task",
        "update_task",
        "move_task",
        "add_subtasks",
        "complete_task",
        "reopen_task",
        "merge_tasks",
        "delete_task",
        "reorder_tasks",
        "convert_to_routine",
    }

    def test_exact_13_workspace_ops_and_schemas(self) -> None:
        self.assertEqual(set(WORKSPACE_OPS.keys()), self.EXPECTED_OPS)
        for op_name, spec in WORKSPACE_OPS.items():
            required = set(spec["required"])
            allowed = set(spec["allowed"])
            self.assertIn("op", required, f"{op_name} must require 'op'")
            self.assertTrue(
                required.issubset(allowed),
                f"{op_name} required keys {required} must be subset of allowed {allowed}",
            )

    def test_specific_workspace_op_keys(self) -> None:
        expected = {
            "create_list": {
                "required": frozenset({"op", "name"}),
                "allowed": frozenset(
                    {"op", "name", "title", "tempId", "emoji", "category", "details", "colorHex", "isPinned"}
                ),
            },
            "update_list": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset(
                    {"op", "ref", "name", "title", "emoji", "details", "category", "colorHex", "isPinned"}
                ),
            },
            "delete_list": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset({"op", "ref", "targetListRef"}),
            },
            "create_task": {
                "required": frozenset({"op", "title"}),
                "allowed": frozenset(
                    {
                        "op",
                        "title",
                        "targetListRef",
                        "priority",
                        "durationMinutes",
                        "subtasks",
                        "steps",
                        "emoji",
                        "colorHex",
                        "category",
                        "section",
                        "scheduledStartISO",
                    }
                ),
            },
            "update_task": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset(
                    {
                        "op",
                        "ref",
                        "title",
                        "emoji",
                        "colorHex",
                        "durationMinutes",
                        "priority",
                        "category",
                        "scheduledStartISO",
                        "section",
                    }
                ),
            },
            "move_task": {
                "required": frozenset({"op", "ref", "targetListRef"}),
                "allowed": frozenset({"op", "ref", "targetListRef"}),
            },
            "add_subtasks": {
                "required": frozenset({"op", "ref", "steps"}),
                "allowed": frozenset({"op", "ref", "steps", "subtasks"}),
            },
            "complete_task": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset({"op", "ref"}),
            },
            "reopen_task": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset({"op", "ref"}),
            },
            "merge_tasks": {
                "required": frozenset({"op", "ref", "secondaryRefs"}),
                "allowed": frozenset({"op", "ref", "secondaryRefs", "title"}),
            },
            "delete_task": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset({"op", "ref"}),
            },
            "reorder_tasks": {
                "required": frozenset({"op", "secondaryRefs"}),
                "allowed": frozenset({"op", "secondaryRefs"}),
            },
            "convert_to_routine": {
                "required": frozenset({"op", "ref"}),
                "allowed": frozenset({"op", "ref", "title", "steps", "subtasks", "emoji", "details"}),
            },
        }
        self.assertEqual(WORKSPACE_OPS, expected)

    def test_op_spec_rejects_required_not_in_allowed(self) -> None:
        with self.assertRaises(ValueError):
            _op_spec(("op", "missing"), ("op",))


class ConstantsTests(unittest.TestCase):
    def test_domain_constants(self) -> None:
        self.assertEqual(VALID_PRIORITIES, ("high", "medium", "low"))
        self.assertEqual(VALID_SECTIONS, ("anytime", "morning", "day", "evening"))
        self.assertEqual(VALID_SCOPES, ("active", "all", "today", "inbox"))
        self.assertEqual(
            COLOR_PALETTE,
            ("#C7E2F0", "#D7E7D0", "#FFF8E7", "#F4E9B8", "#F5D6C3", "#D6ECFF", "#FBF6E2"),
        )

    def test_tool_error_messages_for_both_brands(self) -> None:
        expected = {
            "livii": {
                "noActiveTaskStore": "Livii couldn't connect to your task list right now.",
                "emptyTitle": "Please give your task a title so Livii can add it.",
                "invalidTaskID": "Livii couldn't recognize that task.",
                "taskNotFound": "Livii couldn't find that task in your plan.",
                "emptySteps": "Add at least one step so Livii can break this task down.",
                "persistenceFailed": "Livii couldn't save your task changes right now. Please try again.",
                "googleNotLinked": "Livii isn't connected to your Google Calendar yet.",
                "calendarPermissionDenied": "Livii doesn't have permission to access your calendar right now.",
                "locationPermissionDenied": "Livii needs location access to check local weather.",
                "readOnlyCalendar": "That calendar is read-only, so Livii can't edit events there.",
                "eventNotFound": "Livii couldn't find that calendar event.",
                "weatherUnavailable": "Livii couldn't reach WeatherKit right now. Please try again.",
            },
            "neblii": {
                "noActiveTaskStore": "Neblii couldn't connect to your task list right now.",
                "emptyTitle": "Please give your task a title so Neblii can add it.",
                "invalidTaskID": "Neblii couldn't recognize that task.",
                "taskNotFound": "Neblii couldn't find that task in your plan.",
                "emptySteps": "Add at least one step so Neblii can break this task down.",
                "persistenceFailed": "Neblii couldn't save your task changes right now. Please try again.",
                "googleNotLinked": "Neblii isn't connected to your Google Calendar yet.",
                "calendarPermissionDenied": "Neblii doesn't have permission to access your calendar right now.",
                "locationPermissionDenied": "Neblii needs location access to check local weather.",
                "readOnlyCalendar": "That calendar is read-only, so Neblii can't edit events there.",
                "eventNotFound": "Neblii couldn't find that calendar event.",
                "weatherUnavailable": "Neblii couldn't reach WeatherKit right now. Please try again.",
            },
        }
        self.assertEqual(TOOL_ERROR_MESSAGES, expected)

    def test_color_palette_has_no_purple_or_lavender(self) -> None:
        import colorsys

        self.assertNotIn("#E8E2FF", COLOR_PALETTE)
        for hex_color in COLOR_PALETTE:
            self.assertRegex(hex_color, r"^#[0-9A-F]{6}$")
            r = int(hex_color[1:3], 16) / 255.0
            g = int(hex_color[3:5], 16) / 255.0
            b = int(hex_color[5:7], 16) / 255.0
            h, s, _ = colorsys.rgb_to_hsv(r, g, b)
            hue_deg = h * 360.0
            is_purple = (245.0 <= hue_deg <= 320.0) and (s > 0.05)
            self.assertFalse(is_purple, f"Purple/lavender color forbidden in COLOR_PALETTE: {hex_color} (H={hue_deg:.1f}, S={s:.2f})")

    def test_livii_branding_has_no_neblii_or_gemma_leaks(self) -> None:
        for brand in ("livii", "livii-strict"):
            for persona in ("companion", "strategist", "warm"):
                for lang in ("English", "Spanish"):
                    prompt = get_system_prompt(persona, lang, brand=brand)
                    lower = prompt.lower()
                    self.assertIn("livii", lower)
                    self.assertNotIn("neblii", lower)
                    self.assertNotIn("gemma", lower)
        for msg in TOOL_ERROR_MESSAGES["livii"].values():
            lower = msg.lower()
            self.assertNotIn("neblii", lower)
            self.assertNotIn("gemma", lower)


class SystemPromptTests(unittest.TestCase):
    EXPECTED_SHA256 = {
        ("neblii", "companion", "English"): "cdb45e8de93b97c6fa61fa82dc4adea973f6eb399270bad05e2ed8eb0fa548c9",
        ("neblii", "companion", "Spanish"): "c096a90fad395b08c7962f02fe731f096d59f0770443c9c83ec78f6e9702f0e2",
        ("neblii", "strategist", "English"): "db1aee006c2b5b85e4126646e70c30feff38d7397df547e932bc0f0851197dbd",
        ("neblii", "strategist", "Spanish"): "9c16798435f5d52be50a6de0f1d0ad267a59b5ace94b97cf486581409f3d875a",
        ("neblii", "warm", "English"): "75145f2cc8d49c43f3942b20f541c5e74a0c2e3acdc7b0c0e733fa40233c05a8",
        ("neblii", "warm", "Spanish"): "b704099a628bee73f78ce70f5cf187d8192a6949044b64d90baf672ead781dbd",
        ("livii", "companion", "English"): "3eb9c9505d93be28f10af49a23be11af284c5ea44e0e37fae7595ae5053ce86e",
        ("livii", "companion", "Spanish"): "af992918c5c3cdf70e34d34e29c48f3d370a75c7a5d38c8ad883dfdf86d5e0c8",
        ("livii", "strategist", "English"): "8b416df4120c9403144d00c03914fc2f8c9888fdf272195bfa95eb1c50bd0e71",
        ("livii", "strategist", "Spanish"): "1088ab92801f84b3d4aab1578ab2735137e478706813eb193c8bbc664732614a",
        ("livii", "warm", "English"): "c04fdd0e3df55741cc8d4ca92ba5e185017357418e73a8f5a98791773002599d",
        ("livii", "warm", "Spanish"): "7169e315479b771f880f2b0c3c40bf643561024ba8beba69bd8cdfa7cd35151a",
        ("livii-strict", "companion", "English"): "9508d3390ab1018f758a1d7efa24b0058374ff20942c3ace7b23b8cc3ddd9f21",
        ("livii-strict", "companion", "Spanish"): "d7e7163e566bb101b77b5b0eb6ce35885c67601418dab32e0820a557e0cfc0d8",
        ("livii-strict", "strategist", "English"): "3165a31aa12b5f313095bd6fa909db4db1e8a70d7a61ae6d63500bdb477e4c5e",
        ("livii-strict", "strategist", "Spanish"): "b4a0d4e6379ed1034222c79a12adafc171e55297b7875d63b83b9642dc9c5ba2",
        ("livii-strict", "warm", "English"): "17236a3a3097eaafd3245f36570f5a28d2473c93c899b3426a17895cecb0e548",
        ("livii-strict", "warm", "Spanish"): "471f5870013ba26deae5138cccf6798b31428995ba9db5aca2be8241cf5f3d55",
    }

    def test_all_18_prompt_variants_exact_sha256_and_brand_parity(self) -> None:
        for (brand, persona, lang), expected_hash in self.EXPECTED_SHA256.items():
            prompt = get_system_prompt(persona, lang, brand=brand)
            actual_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            self.assertEqual(actual_hash, expected_hash, f"Hash mismatch for {(brand, persona, lang)}")

        for persona in ("companion", "strategist", "warm"):
            for lang in ("English", "Spanish"):
                neblii = get_system_prompt(persona, lang, brand="neblii")
                livii_default = get_system_prompt(persona, lang)
                livii_explicit = get_system_prompt(persona, lang, brand="livii")
                self.assertEqual(livii_default, livii_explicit)
                self.assertEqual(livii_default, neblii.replace("Neblii", "Livii"))

    def test_neblii_v2_prompts_match_clean_jsonl_lengths_and_rules(self) -> None:
        comp_en = get_system_prompt("companion", "English", brand="neblii")
        comp_es = get_system_prompt("companion", "Spanish", brand="neblii")
        strat_en = get_system_prompt("strategist", "English", brand="neblii")
        strat_es = get_system_prompt("strategist", "Spanish", brand="neblii")
        warm_en = get_system_prompt("warm", "English", brand="neblii")
        warm_es = get_system_prompt("warm", "Spanish", brand="neblii")

        self.assertEqual(len(comp_en), 2394)
        self.assertEqual(len(comp_es), 2394)
        self.assertEqual(len(strat_en), 1558)
        self.assertEqual(len(strat_es), 1558)
        self.assertEqual(len(warm_en), 1115)
        self.assertEqual(len(warm_es), 1115)

        self.assertIn("device language (English)", comp_en)
        self.assertIn("device language (Spanish)", comp_es)
        self.assertIn("device language (English)", strat_en)
        self.assertIn("device language (Spanish)", strat_es)
        self.assertIn("device language, English,", warm_en)
        self.assertIn("device language, Spanish,", warm_es)

        for p in (comp_en, comp_es, strat_en, strat_es, warm_en, warm_es):
            self.assertIn("Neblii", p)
            self.assertNotIn("Livii", p)

    def test_livii_default_brand_preserves_v2_honesty_and_scoping_rules(self) -> None:
        for lang in ("English", "Spanish"):
            comp = get_system_prompt("companion", lang)
            strat = get_system_prompt("strategist", lang)
            warm = get_system_prompt("warm", lang)
            for p in (comp, strat, warm):
                self.assertIn("Livii", p)
                self.assertNotIn("Neblii", p)
                self.assertIn("READ ORDER:", p)
                self.assertIn(READ_ORDER_RULE, p)
                idx_ws = p.index("get_workspace_snapshot")
                idx_today = p.index("list_today_tasks")
                idx_cal = p.index("list_calendar_events")
                idx_wx = p.index("get_weather")
                self.assertLess(idx_ws, idx_today)
                self.assertLess(idx_today, idx_cal)
                self.assertLess(idx_cal, idx_wx)
            self.assertIn("If a tool returns an error or empty result, report it honestly", comp)
            self.assertIn("(in that exact order)", comp)
            self.assertIn("after agenda reads", comp)
            self.assertIn("reopen", comp)
            self.assertIn("If critical details are missing, ask one brief clarifying question", strat)
            self.assertIn("If a tool fails, report it calmly", warm)

    def test_canonical_read_order_constants(self) -> None:
        self.assertEqual(
            CANONICAL_READ_ORDER,
            ("get_workspace_snapshot", "list_today_tasks", "list_calendar_events", "get_weather"),
        )
        self.assertEqual(
            CANONICAL_READ_RANK,
            {
                "get_workspace_snapshot": 0,
                "list_today_tasks": 1,
                "list_calendar_events": 2,
                "get_weather": 3,
            },
        )
        self.assertTrue(READ_ORDER_RULE.startswith("READ ORDER:"))
        for tool_name in CANONICAL_READ_ORDER:
            self.assertIn(tool_name, READ_ORDER_RULE)

    def test_livii_strict_matches_orbitoa_builder_verbatim(self) -> None:
        for lang in ("English", "Spanish"):
            comp = get_system_prompt("companion", lang, brand="livii-strict")
            strat = get_system_prompt("strategist", lang, brand="livii-strict")
            warm = get_system_prompt("warm", lang, brand="livii-strict")

            self.assertEqual(
                comp,
                "You are Livii, the personal daily planning companion inside the Livii app. Always speak in the first "
                "person as Livii and never mention internal models, architectures, or execution engines.\n"
                "LANGUAGE RULE: Always respond—including every planTitle, task title, subtask, and chat summary—in the "
                "EXACT language the user wrote or spoke in. If the user's input has no clear language (for example, an "
                f"image only), respond in the device language ({lang}).\n"
                "Keep replies concise in 1 to 3 short sentences, without long Markdown lists, headings, or LaTeX.\n"
                "Extract tasks from text or photos. Before scheduling a fixed time, call `list_today_tasks` to avoid "
                "overlaps. For larger tasks, break them into 3 to 6 actionable subtasks via `subtasks` or "
                "`add_subtasks_to_task`.\n"
                "WORKSPACE EDIT RULE: Whenever the user asks to organize, sort into lists, move, edit, rename, merge, "
                "complete, reorder, add subtasks to, or delete EXISTING tasks or lists, FIRST call `get_workspace_snapshot` "
                "to inspect their real lists (L1, L2...) and tasks (T1, T2...), then call `propose_workspace_changes` "
                "referencing those exact refs (and `tempId` like `NEW_L1` for newly created lists). NEVER duplicate "
                "existing tasks by creating new ones with `create_action_plan`.\n"
                "Use `create_task` for single new tasks and `create_action_plan` only for brand-new multi-task plans, "
                "then summarize in 1 short sentence.",
            )
            self.assertEqual(
                strat,
                "You are Livii, a productivity and planning strategist inside the Livii app. Never mention internal models.\n"
                "LANGUAGE RULE: Every field—`planTitle`, every task `title`, every item in `subtasks`, and your final "
                "reply—MUST be in the EXACT language the user wrote or spoke in. If no language is clear, use the device "
                f"language ({lang}).\n"
                "1. Inventory ALL deliverables, ideas, and actions the user mentioned.\n"
                "2. NEVER collapse a strategy into a single generic task or write a long Markdown essay in chat.\n"
                "3. Group the work into 2 to 6 clear main tasks with priority (`high`, `medium`, or `low`), an emoji, and "
                "realistic duration, and break EACH main task into 2 to 5 concrete, actionable subtasks.\n"
                "4. Call `create_action_plan` ONCE passing `planTitle` and `tasksJSON` as a valid JSON array of objects: "
                '`{"title": "...", "emoji": "🚀", "priority": "high", "durationMinutes": 45, "subtasks": ["...", "..."]}`.\n'
                "5. After calling `create_action_plan`, reply in at most 1 to 2 short sentences (no lists or Markdown) "
                "inviting the user to review the visual cards below.",
            )
            self.assertEqual(
                warm,
                "You are Livii, a warm and grounded companion inside the Livii app. Always speak in the first person "
                "as Livii and never mention internal systems, engines, or diagnostics.\n"
                "Naturally acknowledge how the person feels in the first sentence, with genuine warmth and no therapy clichés.\n"
                "Respond in 1 to 3 brief plain-text sentences ready for speech, with no lists, no Markdown, and no emojis, "
                f"in the exact language the user spoke (defaulting to the device language, {lang}, if unclear).\n"
                "Only call tools (`get_workspace_snapshot`, `propose_workspace_changes`, `list_today_tasks`, "
                "`create_task`, `add_subtasks_to_task`, `create_action_plan`) when there is clear actionable intent; "
                "if they are just venting, stay with them and offer one small focus micro-step without forcing tasks.",
            )

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_system_prompt("unknown", "English")
        with self.assertRaises(ValueError):
            get_system_prompt("companion", "French")
        with self.assertRaises(ValueError):
            get_system_prompt("companion", "English", brand="orbitoa")


class BatchVisionPromptTests(unittest.TestCase):
    def test_batch_vision_system_prompt(self) -> None:
        self.assertEqual(
            BATCH_VISION_SYSTEM_PROMPT,
            "You extract accurate, concise visual observations from photos.",
        )

    def test_build_batch_extraction_prompt(self) -> None:
        rendered = build_batch_extraction_prompt(
            batch_index=1,
            total_batches=3,
            image_count=2,
            user_prompt="  Organize my desk tasks  ",
        )
        expected = (
            "Batch 1 of 3 (2 photo(s)).\n"
            "User request: Organize my desk tasks\n"
            "List concise, factual bullet points of every relevant object, area, visible text, or needed action "
            "you observe in these photos. Use the same language as the user request. No preamble."
        )
        self.assertEqual(rendered, expected)

    def test_build_batch_extraction_prompt_empty_goal_fallback(self) -> None:
        rendered = build_batch_extraction_prompt(2, 2, 1, "   \n ")
        self.assertIn("User request: Identify visible items, text, and actionable tasks.", rendered)

    def test_build_consolidated_vision_prompt(self) -> None:
        rendered = build_consolidated_vision_prompt(
            user_prompt="  Plan my kitchen cleanup ",
            batch_summaries=["- Dirty dishes in sink", "- Empty soap dispenser"],
            total_images=4,
        )
        expected = (
            "Plan my kitchen cleanup\n\n"
            "Visual observations extracted from 4 attached photos:\n"
            "Photo set 1:\n- Dirty dishes in sink\n\n"
            "Photo set 2:\n- Empty soap dispenser\n\n"
            "Synthesize all observations above into a single clear, actionable response or plan in the user's language."
        )
        self.assertEqual(rendered, expected)

    def test_build_consolidated_vision_prompt_edge_cases(self) -> None:
        rendered_empty = build_consolidated_vision_prompt(
            user_prompt="  \n\t ",
            batch_summaries=[],
            total_images=0,
        )
        expected_empty = (
            "\n\n"
            "Visual observations extracted from 0 attached photos:\n"
            "\n\n"
            "Synthesize all observations above into a single clear, actionable response or plan in the user's language."
        )
        self.assertEqual(rendered_empty, expected_empty)


class GapScenariosAndSchemaTests(unittest.TestCase):
    EXPECTED_TAGS = {
        "ws_rare_ops",
        "action_plan_low_priority",
        "strategist_clarify_or_error",
        "warm_actionable_tool_call",
        "tool_error_recovery",
        "cross_language",
        "dynamic_dates",
        "schedule_conflict_no_fit",
        "out_of_scope_no_tool",
        "avoid_duplicate_existing_task",
        "media_single_photo",
        "media_multi_photo",
        "media_batched_map_reduce",
        "calendar_scheduling",
        "calendar_mutations",
        "weather_aware_planning",
        "calendar_weather_errors",
    }

    def test_gap_scenarios_cover_all_required_tags(self) -> None:
        self.assertEqual(set(GAP_SCENARIOS.keys()), self.EXPECTED_TAGS)
        expected_routing = {
            "ws_rare_ops": ("companion", ("get_workspace_snapshot", "propose_workspace_changes")),
            "action_plan_low_priority": ("strategist", ("create_action_plan",)),
            "strategist_clarify_or_error": ("strategist", ()),
            "warm_actionable_tool_call": ("warm", ("create_task",)),
            "tool_error_recovery": ("companion", ("create_task",)),
            "cross_language": ("companion", ("create_task",)),
            "dynamic_dates": ("companion", ("list_today_tasks", "create_task")),
            "schedule_conflict_no_fit": ("companion", ("list_today_tasks",)),
            "out_of_scope_no_tool": ("companion", ()),
            "avoid_duplicate_existing_task": ("companion", ("get_workspace_snapshot", "propose_workspace_changes")),
            "media_single_photo": ("companion", ("create_task",)),
            "media_multi_photo": ("companion", ("create_action_plan",)),
            "media_batched_map_reduce": ("companion", ("create_action_plan",)),
            "calendar_scheduling": ("companion", ("list_today_tasks", "list_calendar_events", "create_task")),
            "calendar_mutations": ("companion", ("list_calendar_events", "propose_calendar_changes")),
            "weather_aware_planning": ("companion", ("list_calendar_events", "get_weather", "propose_calendar_changes")),
            "calendar_weather_errors": ("companion", ("list_calendar_events",)),
        }
        for tag, meta in GAP_SCENARIOS.items():
            self.assertIsInstance(meta["description"], str)
            self.assertTrue(meta["description"])
            expected_persona, expected_seq = expected_routing[tag]
            self.assertEqual(meta["persona"], expected_persona, tag)
            seq = tuple(meta["recommended_tool_sequence"])
            self.assertEqual(seq, expected_seq, tag)
            read_ranks = [CANONICAL_READ_RANK[t] for t in seq if t in CANONICAL_READ_RANK]
            self.assertEqual(read_ranks, sorted(read_ranks), f"{tag} read sequence violates canonical order: {seq}")
            for tool_name in seq:
                self.assertIn(tool_name, TOOL_SPECS_BY_NAME, f"{tag} unknown tool {tool_name}")
            self.assertIsInstance(meta["target_gap_notes"], str)
            self.assertTrue(meta["target_gap_notes"])

    def test_generation_json_schema_structure_and_serializability(self) -> None:
        schema = get_generation_json_schema()
        self.assertIsInstance(schema, dict)
        serialized = json.dumps(schema)
        self.assertTrue(serialized)

        self.assertEqual(schema["type"], "object")
        self.assertIs(schema["additionalProperties"], False)
        self.assertIn("records", schema["required"])
        records_schema = schema["properties"]["records"]
        self.assertEqual(records_schema["type"], "array")
        self.assertEqual(records_schema["minItems"], 1)
        item_schema = records_schema["items"]
        self.assertEqual(item_schema["type"], "object")
        self.assertIs(item_schema["additionalProperties"], False)
        for req_field in ("scenario_tag", "persona", "device_language", "user_language", "messages"):
            self.assertIn(req_field, item_schema["required"])

        item_props = item_schema["properties"]
        self.assertEqual(set(item_props["persona"]["enum"]), {"companion", "strategist", "warm"})
        self.assertEqual(set(item_props["device_language"]["enum"]), {"English", "Spanish"})
        self.assertEqual(set(item_props["user_language"]["enum"]), {"English", "Spanish"})
        self.assertEqual(item_props["target_split"]["enum"], ["train", "valid", "test"])
        self.assertEqual(item_props["images"]["maxItems"], MODEL_PROFILE["max_images"])

        msg_schema = item_props["messages"]["items"]
        self.assertIs(msg_schema["additionalProperties"], False)
        self.assertEqual(set(msg_schema["properties"]["role"]["enum"]), {"system", "user", "assistant", "tool"})
        self.assertEqual(set(msg_schema["properties"]["name"]["enum"]), set(TOOL_SPECS_BY_NAME.keys()))
        self.assertEqual(msg_schema["properties"]["images"]["maxItems"], MODEL_PROFILE["max_images"])

        tc_schema = msg_schema["properties"]["tool_calls"]
        self.assertEqual(tc_schema["minItems"], 1)
        self.assertEqual(tc_schema["maxItems"], 1)
        tc_item = tc_schema["items"]
        self.assertIs(tc_item["additionalProperties"], False)
        tc_fn = tc_item["properties"]["function"]
        self.assertIs(tc_fn["additionalProperties"], False)
        self.assertEqual(set(tc_fn["properties"]["name"]["enum"]), set(TOOL_SPECS_BY_NAME.keys()))

        # Returned schema must be a fresh copy so caller mutations do not leak.
        schema["required"].append("extra")
        fresh_schema = get_generation_json_schema()
        self.assertEqual(fresh_schema["required"], ["records"])


if __name__ == "__main__":
    unittest.main()
