import random
import unittest

from friendbot import game_text, minigames, quip_judge


class LlmHygieneAndCjkTests(unittest.TestCase):
    def test_strip_think_handles_closed_case_unclosed_and_orphan_tags(self) -> None:
        assert (
            quip_judge.strip_think("<think>secret plan</think>actual joke")
            == "actual joke"
        )
        assert (
            quip_judge.strip_think("<THINK>loud thought</THINK>\nWINNER: 1")
            == "WINNER: 1"
        )
        assert quip_judge.strip_think("<thought>hmm</thought>soup") == "soup"
        assert quip_judge.strip_think("<reasoning>step 1</reasoning>duck") == "duck"
        assert (
            quip_judge.strip_think("truncated thoughts</think>\nfinal answer")
            == "final answer"
        )
        assert quip_judge.strip_think("<think>ran out of tokens mid thought...") == ""
        assert quip_judge.strip_think("good start <think>unclosed tail") == "good start"

    def test_clean_rival_strips_think_meta_and_preserves_cjk(self) -> None:
        raw = (
            "<think>let me think</think>\nSure! Here's my answer:\n「拿着剪贴板的鸭子」"
        )
        assert quip_judge.clean_rival(raw) == "拿着剪贴板的鸭子"
        assert (
            quip_judge.clean_rival("Answer: **a goose with a law degree**")
            == "a goose with a law degree"
        )
        assert quip_judge.clean_rival("1. 温泉里的水豚") == "温泉里的水豚"
        assert quip_judge.clean_rival("<think>unclosed reasoning only") == ""

    def test_parse_ruling_strips_think_and_handles_reversed_order_and_cjk(self) -> None:
        reply = (
            "<think>Option 2 is boring. WINNER: 2</think>\n"
            "REASON: 这个笑话让橘子晃了一下。\n"
            "WINNER: 1"
        )
        ruling = quip_judge.parse_ruling(reply, 2)
        assert ruling is not None
        assert ruling.winner == 0
        assert ruling.reason == "这个笑话让橘子晃了一下。"
        assert "WINNER" not in ruling.reason

        assert quip_judge.parse_ruling("<think>WINNER: 1\nREASON: oops", 2) is None

    def test_clean_answer_preserves_cjk_unicode_and_truncates_safely(self) -> None:
        cjk = "水豚喜欢泡温泉 ♨️ 日本語テスト 한국어"
        assert quip_judge.clean_answer(cjk) == cjk
        dirty = "<think>hidden</think>\u202e@everyone <@123> `code` 你好\u200b世界"
        assert quip_judge.clean_answer(dirty) == "everyone 123 code 你好世界"
        long_cjk = "水豚泡温泉" * 30
        cleaned = quip_judge.clean_answer(long_cjk)
        assert len(cleaned) == quip_judge.MAX_ANSWER
        assert cleaned == long_cjk[: quip_judge.MAX_ANSWER]
        nfd = "a" * 98 + "x\u0301\u0302"
        truncated = quip_judge.clean_answer(nfd)
        assert len(truncated) <= quip_judge.MAX_ANSWER
        assert not truncated.endswith("\u0301")
        assert quip_judge.clean_answer("\u200d\ufe0f   ") == ""


class MinigamesCommandAndCancelTests(unittest.TestCase):
    def test_all_minigames_ignore_bot_commands_and_handle_cancel(self) -> None:
        rng = random.Random(42)
        games: list[minigames.Game] = [
            minigames.Code(rng),
            minigames.Odd(rng),
            minigames.Sum(rng),
            minigames.Next(rng),
            minigames.Dig(rng),
            minigames.Fruits(rng),
            minigames.Mirror(rng),
        ]
        for game in games:
            tries_before = getattr(game, "tries", getattr(game, "digs", None))
            step_cmd = game.answer("?help")
            assert step_cmd.done is False, type(game).__name__
            assert step_cmd.text == game_text.GAME_IGNORED_COMMAND
            step_ws_cmd = game.answer("  ?stop")
            assert step_ws_cmd.done is False, type(game).__name__
            assert getattr(game, "tries", getattr(game, "digs", None)) == tries_before

            step_cancel = game.answer("cancel")
            assert step_cancel.done is True, type(game).__name__
            assert step_cancel.won is False
            assert step_cancel.text == game_text.GAME_CANCELLED

    def test_is_game_message_ignores_commands_and_bots(self) -> None:
        assert minigames.is_game_message("123", 1, 1, 10, 10) is True
        assert minigames.is_game_message("?help", 1, 1, 10, 10) is False
        assert minigames.is_game_message("  ?stop", 1, 1, 10, 10) is False
        assert minigames.is_game_message("123", 1, 1, 10, 10, is_bot=True) is False
        assert minigames.is_game_message("123", 2, 1, 10, 10) is False
        assert minigames.is_game_message("123", 1, 1, 20, 10) is False

    def test_fullwidth_cjk_ime_inputs_work_in_code_and_dig(self) -> None:
        code = minigames.Code(random.Random(0))
        fullwidth = "".join(chr(ord(d) + 0xFEE0) for d in code.secret)
        step = code.answer(fullwidth)
        assert step.done is True and step.won is True

        dig = minigames.Dig(random.Random(0))
        col_ch = chr(ord("a") + dig.spot[0])
        row_ch = str(dig.spot[1] + 1)
        fw_place = chr(ord(col_ch) + 0xFEE0) + chr(ord(row_ch) + 0xFEE0)
        step_dig = dig.answer(fw_place)
        assert step_dig.done is True and step_dig.won is True


if __name__ == "__main__":
    _ = unittest.main()
