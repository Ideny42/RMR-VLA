"""CPU unit tests for RMR-VLA inference utilities (no GPU, simulator, or weights required)."""

from __future__ import annotations

import numpy as np
import pytest

from rmr_vla.config import (
    DEFAULT_ASSETS_DIR,
    LIBERO_MEM_SEEN_LAYOUTS,
    LIBERO_MEM_TASK_LENGTHS,
    LIBERO_MEM_TASKS,
    LIBERO_MEM_UNSEEN_LAYOUTS,
    ROBOMME_CATEGORIES,
    ROBOMME_TASKS,
    InferenceConfig,
)
from rmr_vla.prompts import (
    TraceTracker,
    due_update_frames,
    format_act_prompt,
    format_write_prompt,
    history_window_indices,
    is_usable_trace,
    parse_trace,
    strip_completion_clause,
)
from rmr_vla.proprioception import (
    LiberoMemNormalizer,
    StateNormalizer,
    franka_fk,
    libero_executor_state,
    libero_writer_state,
    quat2axisangle,
    rotate_180,
)
from rmr_vla.weights import flatten_params, unflatten_params
from rmr_vla.wire import pack, unpack


def test_task_definitions():
    assert len(ROBOMME_TASKS) == 16
    grouped = [t for ts in ROBOMME_CATEGORIES.values() for t in ts]
    assert grouped == list(ROBOMME_TASKS)
    assert len(LIBERO_MEM_TASKS) == 10
    assert len(LIBERO_MEM_TASK_LENGTHS) == 10
    assert len(LIBERO_MEM_SEEN_LAYOUTS) == 20 and len(LIBERO_MEM_UNSEEN_LAYOUTS) == 20

    cfg = InferenceConfig()
    assert cfg.benchmark == "robomme"
    assert cfg.history_frames == 32
    assert cfg.update_interval == 16
    assert cfg.exec_steps == 16
    assert cfg.action_horizon == 20
    assert cfg.action_dim == 8
    assert cfg.history_token_budget == 512

    lm_cfg = InferenceConfig.for_benchmark("libero_mem")
    assert lm_cfg.benchmark == "libero_mem"
    assert lm_cfg.history_frames == 32
    assert lm_cfg.update_interval == 16
    assert lm_cfg.exec_steps == 16
    assert lm_cfg.action_horizon == 20
    assert lm_cfg.action_dim == 7


def test_franka_fk_and_state_normalizer():
    norm = StateNormalizer(DEFAULT_ASSETS_DIR / "state_norm.json")
    zeros = np.zeros(7, dtype=np.float64)
    tcp = franka_fk(zeros, tcp=True)
    flange = franka_fk(zeros, tcp=False)
    assert tcp.shape == (3,) and np.isfinite(tcp).all()
    assert np.isclose(np.linalg.norm(tcp - flange), 0.1034, atol=1e-6)

    states = np.zeros((40, 8), dtype=np.float32)
    states[:, 3] = -2.0
    states[:, 5] = 2.0
    states[:, 7] = 0.04

    write_str = norm.format_write_state(states, frame=20)
    moments = write_str.split(" | ")
    assert len(moments) == 5
    for m in moments:
        vals = [int(x) for x in m.split()]
        assert len(vals) == 4 and all(0 <= v <= 255 for v in vals)

    # Frame 0 clamps negative offsets to 0.
    write_str_0 = norm.format_write_state(states[:1], frame=0)
    assert len(set(write_str_0.split(" | "))) == 1

    act_str = norm.format_act_state(states[0])
    act_vals = [int(x) for x in act_str.split()]
    assert len(act_vals) == 8 and all(0 <= v <= 255 for v in act_vals)


def test_libero_mem_proprioception_and_normalizer():
    norm = LiberoMemNormalizer(DEFAULT_ASSETS_DIR / "libero_mem_norm.json")

    # Identity quaternion -> zero axis-angle; 180 deg about x -> [pi, 0, 0].
    np.testing.assert_allclose(quat2axisangle([0.0, 0.0, 0.0, 1.0]), [0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(quat2axisangle([1.0, 0.0, 0.0, 0.0]), [np.pi, 0.0, 0.0], atol=1e-7)

    ee_pos = np.array([-0.1, 0.05, 1.0], dtype=np.float32)
    ee_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gripper = np.array([0.03, -0.03], dtype=np.float32)

    exec_st = libero_executor_state(ee_pos, ee_quat, gripper)
    wri_st = libero_writer_state(ee_pos, gripper)
    assert exec_st.shape == (8,) and wri_st.shape == (4,)
    assert np.isclose(wri_st[3], 0.06, atol=1e-6)

    ee_hist = np.tile(wri_st, (25, 1))
    wri_str = norm.format_write_state(ee_hist, frame=16)
    moments = wri_str.split(" | ")
    assert len(moments) == 5
    for m in moments:
        vals = [int(x) for x in m.split()]
        assert len(vals) == 4 and all(0 <= v <= 255 for v in vals)

    act_str = norm.format_act_state(exec_st)
    act_vals = [int(x) for x in act_str.split()]
    assert len(act_vals) == 8 and all(0 <= v <= 255 for v in act_vals)

    normed = norm.normalize_state(exec_st)
    assert normed.shape == (8,) and np.isfinite(normed).all()

    # Action postprocessing: reorder [dx, dy, dz, gripper, rx, ry, rz] -> OSC_POSE, zero rot, binarize gripper.
    raw = np.zeros((20, 32), dtype=np.float32)
    raw[:, 0] = 1.0   # dx -> +0.4
    raw[:, 3] = 0.25  # gripper > 0 -> +1.0
    raw[10:, 3] = -0.5  # gripper <= 0 -> -1.0
    raw[:, 4:7] = 0.9   # unused rotations -> forced to 0
    osc = norm.postprocess_actions(raw)
    assert osc.shape == (20, 7)
    assert np.allclose(osc[:, 0], 0.4, atol=1e-5)
    assert np.all(osc[:, 3:6] == 0.0)
    assert np.all(osc[:10, 6] == 1.0)
    assert np.all(osc[10:, 6] == -1.0)

    img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    np.testing.assert_array_equal(rotate_180(rotate_180(img)), img)


def test_prompts_and_trace_parsing():
    line = (
        "Observation: done: pressed button | Event: swap#1 slot1-slot2 | "
        "Memory: step 1; slot1 <94,168> red | "
        "Subgoal: pick up the container at <94,168> until picked up"
    )
    parsed = parse_trace(line)
    assert parsed["observation"] == "done: pressed button"
    assert parsed["event"] == "swap#1 slot1-slot2"
    assert parsed["memory"] == "step 1; slot1 <94,168> red"
    assert parsed["subgoal"] == "pick up the container at <94,168> until picked up"
    assert is_usable_trace(line)
    assert strip_completion_clause(parsed["subgoal"]) == "pick up the container at <94,168>"

    # First prompt without previous trace (with phase, RoboMME; without phase, LIBERO-Mem).
    p0 = format_write_prompt("Pick the red cube.", None, "1 2 3 4", "watch")
    assert p0 == "Task: Pick the red cube. Phase: watch. Robot state: 1 2 3 4. Previous: none. Next:"

    p0_lm = format_write_prompt("pick up the bowl", None, "1 2 3 4", None)
    assert p0_lm == "Task: pick up the bowl. Robot state: 1 2 3 4. Previous: none. Next:"

    # Recurrent prompt carries previous memory and subgoal only.
    p1 = format_write_prompt("Pick the red cube.", parsed, "1 2 3 4", "act")
    assert (
        p1
        == "Task: Pick the red cube. Phase: act. Robot state: 1 2 3 4. "
        "Previous memory: step 1; slot1 <94,168> red | "
        "Previous subgoal: pick up the container at <94,168> until picked up Next:"
    )

    act_p = format_act_prompt("Pick_the_red_cube", parsed["subgoal"], "10 20 30 40 50 60 70 80")
    assert act_p == (
        "Task: Pick the red cube;\n"
        "Current Subgoal: pick up the container at <94,168>;\n"
        "State: 10 20 30 40 50 60 70 80;\n"
        "Action: "
    )


def test_trace_tracker_persistence():
    tracker = TraceTracker()
    g1, ok1 = tracker.observe(
        "Observation: still | Event: none | Memory: step 0 | Subgoal: press the button until pressed"
    )
    assert ok1 and g1 == "press the button until pressed"

    # Malformed line keeps previous subgoal and records failure.
    g2, ok2 = tracker.observe("malformed output without fields")
    assert not ok2 and g2 == "press the button until pressed"
    assert len(tracker.failures) == 1

    # Subgoal containing a stray separator is rejected.
    g3, ok3 = tracker.observe(
        "Observation: still | Event: none | Memory: step 0 | Subgoal: bad | extra"
    )
    assert not ok3 and g3 == "press the button until pressed"
    assert len(tracker.failures) == 2


def test_update_schedule_and_history_window():
    # Video episode: 100 initial frames (0..99), exec_start = 99.
    assert due_update_frames(100, [], exec_start=99, interval=16) == [0, 16, 32, 48, 64, 80, 96, 99]
    # After 16 execution steps (frames = 116), next update is 99 + 16 = 115.
    assert due_update_frames(116, [0, 16, 32, 48, 64, 80, 96, 99], exec_start=99, interval=16) == [115]

    # Non-video episode (RoboMME non-video or LIBERO-Mem): exec_start = 0.
    assert due_update_frames(1, [], exec_start=0, interval=16) == [0]
    assert due_update_frames(17, [0], exec_start=0, interval=16) == [16]
    assert due_update_frames(33, [0, 16], exec_start=0, interval=16) == [32]

    # 32-frame history window, clamped at the start of the episode.
    np.testing.assert_array_equal(history_window_indices(0, 32), np.array([0]))
    np.testing.assert_array_equal(history_window_indices(15, 32), np.arange(0, 16))
    np.testing.assert_array_equal(history_window_indices(31, 32), np.arange(0, 32))
    np.testing.assert_array_equal(history_window_indices(115, 32), np.arange(84, 116))

    with pytest.raises(ValueError):
        history_window_indices(10, 0)


def test_param_tree_roundtrip():
    tree = {
        "PaliGemma": {"llm": {"embedder": {"input_embedding": np.arange(6, dtype=np.float32).reshape(2, 3)}}},
        "action_out_proj": {"kernel": np.ones((4, 2), dtype=np.float32), "bias": np.zeros(2, dtype=np.float32)},
    }
    flat = flatten_params(tree)
    assert set(flat) == {
        "PaliGemma/llm/embedder/input_embedding",
        "action_out_proj/kernel",
        "action_out_proj/bias",
    }
    restored = unflatten_params(flat)
    np.testing.assert_array_equal(
        restored["PaliGemma"]["llm"]["embedder"]["input_embedding"],
        tree["PaliGemma"]["llm"]["embedder"]["input_embedding"],
    )


def test_wire_roundtrip():
    pytest.importorskip("msgpack")
    payload = {
        "op": "infer",
        "front_image": np.random.randint(0, 255, size=(4, 4, 3), dtype=np.uint8),
        "state": np.linspace(-1.0, 1.0, 8, dtype=np.float32),
        "instruction": "test goal",
    }
    decoded = unpack(pack(payload))
    assert decoded["op"] == "infer"
    assert decoded["instruction"] == "test goal"
    np.testing.assert_array_equal(decoded["front_image"], payload["front_image"])
    np.testing.assert_array_equal(decoded["state"], payload["state"])


def _make_fake_session(cfg: InferenceConfig, norm, sample_line: str):
    from rmr_vla.policy import EpisodeSession

    class _FakeModel:
        def __init__(self):
            self.cfg = cfg
            self.state_norm = norm
            self._model_action_dim = 32
            self.prompts = []

        def encode_history(self, imgs):
            return np.zeros((len(imgs), 16, 2048), dtype=np.float16)

        def encode_current(self, img):
            return np.ones((256, 2048), dtype=np.float16)

        def write_prompt_fits(self, prompt_text):
            return True

        def act_prompt_fits(self, instruction, subgoal, state):
            return True

        def write_trace(self, history, frame, current, anchor, prompt_text):
            self.prompts.append((frame, prompt_text))
            return sample_line

    model = _FakeModel()
    sess = EpisodeSession.__new__(EpisodeSession)
    sess.model = model
    sess.cfg = cfg
    sess._writer_state_dim = 4 if cfg.benchmark == "libero_mem" else 8
    sess.frames = 0
    sess.exec_start = 0 if cfg.benchmark == "libero_mem" else None
    sess.history = np.zeros((100, 16, 2048), dtype=np.float16)
    sess.states = np.zeros((100, sess._writer_state_dim), dtype=np.float32)
    sess.scheduled_images = {}
    sess.last_image = None
    sess.anchor_feature = None
    sess.trace_lines = []
    sess.instruction = None
    sess.tracker = TraceTracker()
    sess.last_sent_subgoal = ""
    return sess, model


def test_episode_session_trace_schedule_robomme():
    norm = StateNormalizer(DEFAULT_ASSETS_DIR / "state_norm.json")
    sample = (
        "Observation: still | Event: none | Memory: step 0; red <90,120> | "
        "Subgoal: pick up the red cube at <90,120> until picked up"
    )
    sess, model = _make_fake_session(InferenceConfig.for_benchmark("robomme"), norm, sample)

    # Initial viewing video of 35 frames (0..34), then 16 execution steps (35..50).
    assert sess.add_frames(np.zeros((35, 256, 256, 3), dtype=np.uint8), np.zeros((35, 8), dtype=np.float32)) == 35
    lines0 = sess.update_trace("Pick up the red cube.")
    assert [r["frame"] for r in lines0] == [0, 16, 32, 34]
    assert [r["phase"] for r in lines0] == ["watch", "watch", "watch", "act"]
    assert "Previous: none." in model.prompts[0][1]
    assert "Previous memory: step 0; red <90,120>" in model.prompts[1][1]

    assert sess.add_frames(np.zeros((16, 256, 256, 3), dtype=np.uint8), np.zeros((16, 8), dtype=np.float32)) == 51
    lines1 = sess.update_trace("Pick up the red cube.")
    assert [r["frame"] for r in lines1] == [50]
    assert lines1[0]["phase"] == "act"


def test_episode_session_trace_schedule_libero_mem():
    norm = LiberoMemNormalizer(DEFAULT_ASSETS_DIR / "libero_mem_norm.json")
    sample = (
        "Observation: still | Event: none | Memory: step 0; bowl <140,120>; placed 0 of 3 | "
        "Subgoal: pick up the bowl at <140,120> (1 of 3) until picked up"
    )
    sess, model = _make_fake_session(InferenceConfig.for_benchmark("libero_mem"), norm, sample)

    # Frame 0: the write pass has no Phase: prefix.
    assert sess.add_frames(np.zeros((1, 256, 256, 3), dtype=np.uint8), np.zeros((1, 4), dtype=np.float32)) == 1
    lines0 = sess.update_trace("lift the bowl and place it back on the plate 3 times")
    assert [r["frame"] for r in lines0] == [0]
    assert lines0[0]["phase"] is None
    assert "Phase:" not in model.prompts[0][1]
    assert "Previous: none." in model.prompts[0][1]

    # Steps 1..16 observed frame-by-frame -> next update due at frame 16.
    for _ in range(16):
        sess.add_frames(np.zeros((1, 256, 256, 3), dtype=np.uint8), np.zeros((1, 4), dtype=np.float32))
    lines1 = sess.update_trace("lift the bowl and place it back on the plate 3 times")
    assert [r["frame"] for r in lines1] == [16]
    assert "Previous memory: step 0; bowl <140,120>; placed 0 of 3" in model.prompts[1][1]
