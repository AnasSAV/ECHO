"""The assistant, with a scripted stand-in for its language model."""
import asyncio
import json

import httpx
import pandas as pd
import pytest

from app.api.routes import assistant as route, evaluation
from app.assistant import charts, conversation, guide, tools
from app.assistant.numbers import known_numbers, unsupported
from app.core.settings import settings

ROWS = [("a.wav", "angry", "angry"), ("b.wav", "angry", "happy"), ("c.wav", "happy", "happy"), ("d.wav", "sad", "sad")]


class Model:
    """Answers with what the test has prepared, and remembers what it was asked"""

    def __init__(self):
        self.replies, self.asked, self.status = [], [], 200
        self.first, self.chosen = ("calculate", {"expression": "1 + 1"}), None

    def says(self, text: str, *calls: tuple[str, dict | str]):
        self.replies.append((text, calls))
        return self

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(self.status)
        self.asked.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "the request exceeds the available context size"}})
        if "response_format" in self.asked[-1]:   # it has to choose a first lookup
            self.chosen = self.asked.pop()
            name, arguments = self.first
            return httpx.Response(200, text="data: " + json.dumps({"choices": [{"delta": {"content": json.dumps({"name": name, "arguments": arguments})}}]}) + "\n\n")
        text, calls = self.replies.pop(0)
        deltas = [{"content": text[i:i + 7]} for i in range(0, len(text), 7)]
        for i, (name, arguments) in enumerate(calls):
            written = arguments if isinstance(arguments, str) else json.dumps(arguments)
            deltas += [{"tool_calls": [{"index": i, "id": f"id{i}", "function": {"name": name, "arguments": written[:5]}}]},
                       {"tool_calls": [{"index": i, "function": {"arguments": written[5:]}}]}]
        lines = [{"choices": [{"delta": delta, "finish_reason": None}]} for delta in deltas]
        lines.append({"choices": [{"delta": {}, "finish_reason": "tool_calls" if calls else "stop"}]})
        return httpx.Response(200, text="".join(f"data: {json.dumps(line)}\n\n" for line in lines) + "data: [DONE]\n\n")


@pytest.fixture
def model(monkeypatch):
    stand_in = Model()
    monkeypatch.setattr(settings, "ASSISTANT_URL", "http://model")
    monkeypatch.setattr(conversation, "_client", lambda: httpx.AsyncClient(base_url="http://model", transport=httpx.MockTransport(stand_in.handle)))
    return stand_in


@pytest.fixture
def results(monkeypatch):
    """Four predicted clips of a dataset with ten"""
    async def evaluate(request, model, dataset):
        rows = [{"filename": f, "reference": r, "predicted": p, "correct": r == p, "confidence": 0.6} for f, r, p in ROWS]
        return {"model": model, "dataset": dataset, "task": "emotion", "dataset_in_training": True, "labelled_files": 10, "predicted_files": 4,
                "unknown_labels": 0, "files": rows, "grouped": [], "scores": {
                    "accuracy": 0.75, "balanced_accuracy": 0.8333, "mean_confidence": 0.6, "most_common_share": 0.5, "labels": ["angry", "happy", "sad"],
                    "confusion": [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
                    "per_class": [{"label": "angry", "files": 2, "recall": 0.5, "precision": 1.0}]}}
    monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
    monkeypatch.setattr(tools, "_label", lambda dataset: dataset.upper())   # the name depends on what is installed


async def ask(client, text="How good is it?", **more) -> list[dict]:
    response = await client.post("/assistant/ask", json={"messages": [{"role": "user", "text": text}], **more})
    assert response.status_code == 200, response.text
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


def answer_of(events: list[dict]) -> str:
    text = ""
    for event in events:
        text = "" if event["type"] == "clear" else text + event.get("text", "")
    return text


def last_message(model: Model) -> str:
    return model.asked[-1]["messages"][-1]["content"]


class TestConversation:
    async def test_looks_things_up_and_names_its_source(self, client, model, results):
        model.first = ("dataset_results", {"model": "wavlm", "dataset": "tess"})
        model.says("It is right in 75% of cases [1].")
        events = await ask(client, view={"model": "wavlm", "dataset": "tess"})
        assert [e["type"] for e in events if e["type"] != "text"] == ["step", "source", "done"]
        assert answer_of(events) == "It is right in 75% of cases [1]."
        source = next(e for e in events if e["type"] == "source")
        assert source == {"type": "source", "number": 1, "title": "Results of WavLM on TESS", "tool": "dataset_results",
                          "arguments": {"model": "wavlm", "dataset": "tess"}}
        assert events[-1] == {"type": "done", "unsupported": [], "cut_off": False}
        read = json.loads(last_message(model))
        assert read["accuracy"] == "75.0%" and "4 of 10" in read["caution"] and "trained" in read["caution_training"]
        assert read["other_models_that_do_the_same_and_are_not_part_of_this"] == ["Wav2Vec2"]
        assert (read["files_right"], read["files_wrong"]) == (3, 1)
        assert read["average_confidence"] == "60.0%, 15.0 points below the accuracy: less sure than it could be"
        assert read["accuracy_of_always_guessing_the_most_common_emotion"] == "50.0%; the model is right 1.5 times as often"
        assert read["most_common_mistakes"] == ["1 angry files predicted as happy"]
        assert read["accuracy_for_clips_of_each_emotion"] == {"angry": "50.0% of 2 files"}

    async def test_made_up_numbers_are_sent_back_once(self, client, model, results):
        look = ("dataset_results", {"model": "wavlm", "dataset": "tess"})
        model.first = look
        model.says("It is right in 91.4% of cases.").says("It is right in 75% of cases.")
        events = await ask(client)
        assert "91.4%" in last_message(model)
        assert answer_of(events) == "It is right in 75% of cases." and events[-1]["unsupported"] == []

    async def test_numbers_that_stay_made_up_are_pointed_out(self, client, model):
        model.says("About 91.4%.").says("Still 91.4%.")
        events = await ask(client)
        assert answer_of(events) == "Still 91.4%." and events[-1]["unsupported"] == ["91.4%"]

    async def test_names_of_tools_are_sent_back_too(self, client, model):
        model.says("Use the compare_models function.").says("Open the Compare tab.")
        assert answer_of(await ask(client)) == "Open the Compare tab."
        assert "compare_models" in last_message(model)

    async def test_the_first_step_is_a_lookup(self, client, model):
        """It can only choose a tool, and isn't asked to once more"""
        model.says("2.")
        await ask(client)
        choices = model.chosen["response_format"]["json_schema"]["schema"]["anyOf"]
        assert "dataset_results" in [c["properties"]["name"]["const"] for c in choices]
        assert "Which tool" in model.chosen["messages"][-1]["content"] and "Which tool" not in json.dumps(model.asked)
        assert model.chosen["tools"] == model.asked[0]["tools"]   # else the server would read everything twice

    async def test_a_choice_that_cannot_be_read(self, client, model):
        model.first = ("calculate", None)
        model.says("Hello!")
        assert answer_of(await ask(client, "Hi")) == "Hello!"

    async def test_a_choice_that_the_model_refuses(self, client, model, monkeypatch):
        answer = model.handle

        def handle(request):
            return httpx.Response(500, text="JSON schema error") if b"response_format" in request.content else answer(request)
        monkeypatch.setattr(conversation, "_client", lambda: httpx.AsyncClient(base_url="http://model", transport=httpx.MockTransport(handle)))
        model.says("I don't know.")
        assert answer_of(await ask(client)) == "I don't know."

    async def test_mistakes_with_tools_are_explained_to_the_model(self, client, model, results):
        model.says("", ("dataset_results", '{"model": '), ("no_such_tool", {}), ("dataset_results", {"model": "wavlm"}),
                   ("clip_result", {"model": "wavlm"})).says("I can't tell.")
        events = await ask(client)
        told = [json.loads(m["content"])["error"] for m in model.asked[-1]["messages"][4:] if m["role"] == "tool"]
        assert ["JSON" in told[0], "no tool" in told[1], "dataset" in told[2], "No clip is selected" in told[3]] == [True] * 4
        assert len([e for e in events if e["type"] == "source"]) == 1 and events[-1]["type"] == "done"

    async def test_it_has_to_come_to_an_end(self, client, model, results):
        for i in range(1, conversation._MOST_STEPS):
            model.says("", ("calculate", {"expression": f"{i} + 1"}))
        model.says("Enough.")
        events = await ask(client)
        assert answer_of(events) == "Enough." and "tools" not in model.asked[-1] and "tools" in model.asked[-2]

    async def test_the_same_is_not_looked_up_twice(self, client, model, results):
        look = ("dataset_results", {"model": "wavlm", "dataset": "tess"})
        model.first = look
        model.says("", look).says("75%.")
        events = await ask(client)
        assert len([e for e in events if e["type"] == "source"]) == 1 and "already" in model.asked[-1]["messages"][-1]["content"]

    async def test_it_knows_what_it_looked_up_before(self, client, model):
        """Asked whether it had looked at something, it would say yes otherwise"""
        model.says("No.")
        await client.post("/assistant/ask", json={"messages": [
            {"role": "user", "text": "Which is best?"}, {"role": "assistant", "text": "Base [1].", "sources": ["Results of Whisper Base"]},
            {"role": "user", "text": "And now?"}, {"role": "assistant", "text": "Still."}, {"role": "user", "text": "Did you look at Large?"}]})
        said = next(m["content"] for m in model.asked[-1]["messages"][::-1] if m["role"] == "user")
        assert "for “Which is best?”: Results of Whisper Base; for “And now?”: nothing" in said
        assert "looked up only now. For your earlier answers you had looked up: Results of Whisper Base" in last_message(model)

    async def test_earlier_answers_lose_their_source_numbers(self, client, model):
        model.says("Yes.")
        response = await client.post("/assistant/ask", json={"messages": [
            {"role": "user", "text": "How many?"}, {"role": "assistant", "text": "It was 1,234 [1]."}, {"role": "user", "text": "Sure?"}]})
        assert response.status_code == 200
        assert model.asked[0]["messages"][2]["content"] == "It was 1,234."

    @pytest.mark.parametrize("status, message", [(400, "more than the assistant can read"), (500, "more than the assistant can read")])
    async def test_a_refusal_of_the_model_becomes_an_event(self, client, model, status, message):
        model.status = status
        events = await ask(client)
        assert events[-1]["type"] == "error" and message in events[-1]["message"]
        assert conversation._answering == 0


class TestTheConnection:
    async def test_it_gives_signs_of_life(self, monkeypatch):
        monkeypatch.setattr(route, "_QUIET_SECONDS", 0.01)

        async def slow():
            await asyncio.sleep(0.05)
            yield {"type": "text", "text": "é"}
        lines = [line async for line in route._as_lines(slow())]
        assert lines[0] == ": still here\n\n" and lines[-1] == 'data: {"type": "text", "text": "é"}\n\n'

    async def test_it_stops_when_the_person_leaves(self):
        stopped = asyncio.Event()

        async def endless():
            try:
                yield {"type": "thinking"}
                await asyncio.sleep(60)
            finally:
                stopped.set()
        lines = route._as_lines(endless())
        await anext(lines)
        waiting = asyncio.ensure_future(anext(lines))
        await asyncio.sleep(0.01)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert stopped.is_set()


class TestWhoMayAsk:
    async def test_without_an_assistant(self, client):
        assert (await client.get("/assistant")).json()["offered"] is False
        assert (await client.post("/assistant/ask", json={"messages": [{"role": "user", "text": "Hi"}]})).status_code == 404

    async def test_status(self, client, model):
        assert (await client.get("/assistant")).json() == {"offered": True, "ready": True, "model": settings.ASSISTANT_NAME}
        model.status = 503   # still loading
        assert (await client.get("/assistant")).json()["ready"] is False

    async def test_a_question_is_needed(self, client, model):
        for messages in ([{"role": "user", "text": " "}], [{"role": "assistant", "text": "Hi"}]):
            assert (await client.post("/assistant/ask", json={"messages": messages})).status_code == 400

    async def test_a_limit_of_questions_per_day(self, client, model, monkeypatch):
        from app.core import visitors
        visitors.forget_all()
        monkeypatch.setattr(settings, "VISITOR_ADDRESS_HEADER", "CF-Connecting-IP")
        monkeypatch.setattr(settings, "VISITOR_QUESTIONS_PER_DAY", 1)
        body = {"messages": [{"role": "user", "text": "Hi"}]}
        model.says("Hello.")
        assert [(await client.post("/assistant/ask", json=body, headers={"CF-Connecting-IP": ip})).status_code
                for ip in ("203.0.113.7", "203.0.113.7")] == [200, 429]
        visitors.forget_all()

    async def test_too_many_at_once(self, client, model, monkeypatch):
        monkeypatch.setattr(conversation, "_answering", settings.ASSISTANT_WAITING)
        assert (await client.post("/assistant/ask", json={"messages": [{"role": "user", "text": "Hi"}]})).status_code == 503

    @pytest.mark.parametrize("arguments, uploads", [
        ({"file": "x"}, {"x": "/etc/passwd"}), ({"file": "x"}, {"x": "uploads/sessions/someone/datasets/theirs/x.wav"}),
        ({"file": "../../../../etc/passwd", "dataset": "tess"}, {}), ({"file": "x.wav", "dataset": "custom:theirs"}, {})])
    async def test_only_what_the_page_can_open(self, client, model, arguments, uploads):
        """It goes through the same checks as every other request"""
        model.says("I can't.")
        events = await ask(client, attachments=[{"kind": "result", "name": "Clip", "tool": "clip_sound", "arguments": arguments, "uploads": uploads}])
        assert '"error"' in last_message(model) and not [e for e in events if e["type"] == "source"]


class TestAttachments:
    async def test_a_result_is_looked_up_again(self, client, model, results):
        model.says("75% [1].")
        events = await ask(client, attachments=[{"kind": "result", "name": "My results", "tool": "dataset_results",
                                                 "arguments": {"model": "wavlm", "dataset": "tess"}}])
        assert next(e for e in events if e["type"] == "source")["title"] == "My results"
        assert '"accuracy": "75.0%"' in last_message(model)

    async def test_a_chart_comes_with_its_numbers_and_what_they_say(self, client, model):
        model.says("Most of it, 80%, falls on “cat” [1].")
        chart = {"kind": "chart", "name": "The clip on one timeline", "note": "ECHO with the model Whisper Base", "about": "Most saliency falls on “cat” with 80% of all.",
                 "content": "words,share (%)\r\nthe,20\r\ncat,80\r\n"}
        events = await ask(client, view={"model": "wavlm"}, attachments=[chart])
        read = last_message(model)
        assert "from ECHO with the model Whisper Base. Most saliency" in read and '{"words": "cat", "share (%)": 80}' in read
        assert model.chosen is None   # everything is there, so nothing has to be looked up
        assert [e["title"] for e in events if e["type"] == "source"] == ["The clip on one timeline"] and events[-1]["unsupported"] == []

    async def test_a_long_list_can_be_asked_about(self, client, model):
        model.first = ("table_question", {"table": "Files"})
        text = "City,Score\n" + "\n".join(f"{'Galle' if i % 2 else 'Kandy'},{i}" for i in range(100))
        model.says("", ("table_question", {"table": "Files", "measure": "mean", "column": "score", "conditions": [
            {"column": "city", "comparison": "is", "value": "galle"}]})).says("50 [3].")
        events = await ask(client, attachments=[{"kind": "chart", "name": "Files", "content": text}])
        assert json.loads(last_message(model))["mean_of_score"] == 50.0 and events[-1]["type"] == "done"
        assert "table_question" in [t["function"]["name"] for t in model.asked[0]["tools"]]

    async def test_a_chart_without_numbers(self, client, model):
        events = await ask(client, attachments=[{"kind": "chart", "name": "Empty", "content": "a,b\r\n"}])
        assert events[-1] == {"type": "error", "message": "Empty has no numbers yet."} and not model.asked

    @pytest.mark.parametrize("attachment", [
        {"kind": "picture", "name": "p.png", "content": "data:image/png;base64,AAAA"}, {"kind": "file", "name": "t.txt", "content": "Hi"},
        {"kind": "chart", "name": "Large", "content": "x" * 2_000_001}])
    async def test_only_charts_and_results_are_taken(self, client, model, attachment):
        response = await client.post("/assistant/ask", json={"messages": [{"role": "user", "text": "Hi"}], "attachments": [attachment]})
        assert response.status_code == 422 and not model.asked


class TestTables:
    rows = pd.DataFrame({"City": ["Galle", "Kandy", "galle "], "Score": [1, 2, 6]})

    def test_queries(self):
        ask = lambda *a, **k: charts.query_table(self.rows, *a, **k)  # noqa: E731
        assert ask([], "mean", "score", "city")["groups"][0]["mean_of_score"] in (6.0, 3.5)
        assert ask([{"column": "city", "comparison": "is", "value": "GALLE"}], "sum", "score", None)["sum_of_score"] == 7
        assert ask([{"column": "score", "comparison": "above", "value": "1.5"}], "count", None, None)["rows_that_match"] == 2

    @pytest.mark.parametrize("query, message", [
        (([], "mean", "height", None), "no column height"), (([], "mean", None, None), "needs a column"), (([], "max", "city", None), "no numbers"),
        (([{"column": "score", "comparison": "above", "value": "many"}], "count", None, None), "isn't a number")])
    def test_mistakes(self, query, message):
        with pytest.raises(ValueError, match=message):
            charts.query_table(self.rows, *query)

    def test_small_tables_are_shown_whole(self):
        assert len(charts.describe_table(self.rows)["all_rows"]) == 3
        assert len(charts.describe_table(pd.concat([self.rows] * 40))["first_12_rows"]) == 12


class TestNumbers:
    known = known_numbers(['{"rate": "8.67%", "files": 1,234, "share": 0.415, "drop": -3.2}'])

    @pytest.mark.parametrize("answer", [
        "8.67%", "8.7%", "about 9%", "1,234 files", "1234", "41.5%", "58.5% are wrong", "91.3% are right", "It fell by 3.2", "3 of them [12]",
        "8,67 % en français", "`layer 77`", "clip sample-000954.mp3", "1. First\n2. Then", "Whisper-v3"])
    def test_supported(self, answer):
        assert unsupported(answer, self.known) == []

    @pytest.mark.parametrize("answer, missing", [("8.5%", ["8.5%"]), ("12% and 12%", ["12%"]), ("1,235 files", ["1,235"]), ("2.5 s", ["2.5"]), ("9,1 %", ["9.1 %"])])
    def test_unsupported(self, answer, missing):
        assert unsupported(answer, self.known) == missing


class TestTools:
    @pytest.mark.parametrize("expression, result", [("(73.1 - 41.0) / 41.0 * 100", 78.2927), ("mean(3, 5, 8)", 5.3333), ("-2 + max(1, 4)", 2)])
    async def test_calculate(self, expression, result):
        assert (await tools.calculate(None, tools.Calculation(expression=expression)))["result"] == result

    @pytest.mark.parametrize("expression", ["9 ** 9 ** 9", "__import__('os')", "1 / 0", "'a' * 9", "(1).real", "2 +", "[1][0]", "1e999 * 0"])
    async def test_only_calculate(self, expression):
        with pytest.raises(tools.ToolError):
            result = await tools.calculate(None, tools.Calculation(expression=expression))
            json.dumps(result, allow_nan=False)

    async def test_find_files(self, results):
        context = tools.Context(None, "wavlm", "tess")
        found = await tools.find_files(context, tools.Files(model="wavlm", dataset="tess", label="Angry", predicted="happy"))
        assert found["files_that_match"] == 1 and found["files"][0]["file"] == "b.wav"
        assert (found["counted"], found["they_are"]) == ("files: labelled Angry, taken for happy", "50.0% of 2 files of that emotion or group")
        assert (await tools.find_files(context, tools.Files(model="wavlm", dataset="tess", which="right")))["files_that_match"] == 3
        # How often is it right when it says happy?
        said = await tools.find_files(context, tools.Files(model="wavlm", dataset="tess", predicted="happy"))
        assert said["the_model_was_right_on"] == "1 of them, 50.0%" and "they_are" not in said
        # The worst files alone made the assistant think that all are like that, and make up reasons
        worst = await tools.find_files(context, tools.Files(model="wavlm", dataset="tess", count=1))
        assert "3 of these 4 files have no mistake" in worst["order"] and worst["why_files_go_wrong"].startswith("ECHO doesn't know")
        with pytest.raises(tools.ToolError, match="The emotions are: angry, happy, sad"):
            await tools.find_files(context, tools.Files(model="wavlm", dataset="tess", label="bored"))

    async def test_groups_come_with_the_overall_result(self, monkeypatch):
        """Without it, the assistant took one of the groups for all files"""
        async def evaluate(request, model, dataset):
            group = {"name": "us", "files": 2, "speakers": None, "error_rate": 0.06, "low": None, "high": None, "verdict": "unclear"}
            return {"model": model, "dataset": dataset, "task": "transcription", "labelled_files": 4, "predicted_files": 4, "files": [{"filename": f"{i}.wav"} for i in range(4)],
                    "dataset_in_training": False, "scores": {"word_error_rate": 0.0867}, "grouped": [{"column": "accent", "groups": [group]}]}
        monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
        monkeypatch.setattr(tools, "get_session_id", lambda _: None)
        monkeypatch.setattr(tools, "load_metadata", lambda *_: [{"filename": "clips/0.wav", "Accent": "us"}, {"filename": "1.wav", "Accent": "us"},
                                                                {"filename": "2.wav", "Accent": "india"}, {"filename": "3.wav", "Accent": "unknown"}])
        found = await tools.group_results_tool(tools.Context(None), tools.ForGroups(model="whisper-base", dataset="any"))
        assert found["overall_word_error_rate_of_all_files"] == "8.7%"
        split = found["splits"][0]
        assert split["groups"][0]["share_of_files"] == "50.0%"
        assert split["in_short"].startswith("These files can't tell")   # it took "not clearly different" for "the same"
        assert (split["files_that_say_the_accent"], split["files_that_don't_say_the_accent"]) == (3, 1)

    async def test_a_word_is_not_a_group(self, monkeypatch):
        """Asked for clips about a boy, small models look for an age of that name"""
        async def evaluate(request, model, dataset):
            files = [{"filename": f"{i}.wav", "reference": text, "predicted": text, "word_error_rate": 0} for i, text in enumerate(["the boy ran", "a boy", "the sea"])]
            return {"model": model, "dataset": dataset, "task": "transcription", "labelled_files": 3, "predicted_files": 3, "files": files, "dataset_in_training": False}
        monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
        monkeypatch.setattr(tools, "load_metadata", lambda *_: [{"filename": "0.wav", "age": "teens"}])
        monkeypatch.setattr(tools, "get_session_id", lambda _: None)
        with pytest.raises(tools.ToolError, match="“Boy” is said or predicted in 2 files"):
            await tools.find_files(tools.Context(None), tools.Files(model="whisper-base", dataset="any", column="age", value="Boy"))

    async def test_compare_models_uses_the_same_files(self, monkeypatch):
        """Of 60 clips, the second model has only 50, and is right more often on them"""
        async def evaluate(request, model, dataset):
            files = [{"filename": f"{i}.wav", "reference": "sad", "predicted": "x", "correct": i % 2 == 0 if model == "wavlm" else i % 10 != 0}
                     for i in range(60 if model == "wavlm" else 50)]
            return {"model": model, "dataset": dataset, "task": "emotion", "labelled_files": 60, "predicted_files": len(files), "files": files, "dataset_in_training": False}
        monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
        monkeypatch.setattr(tools, "load_metadata", lambda *_: [])
        monkeypatch.setattr(tools, "get_session_id", lambda _: None)
        found = await tools.compare_models(tools.Context(None), tools.TwoModels(first_model="wavlm", second_model="wav2vec2", dataset="tess"))
        assert found["files_both_predicted"] == 50
        assert (found["WavLM"]["accuracy"], found["Wav2Vec2"]["accuracy"]) == ("50.0%", "90.0%")
        assert found["difference_in_percentage_points"] == "40.0" and found["verdict"].startswith("Wav2Vec2 is clearly better")

    @pytest.mark.parametrize("trained, verdict", [(False, "Whisper Large v3 is clearly the best on 1 dataset (Speech)."), (True, "can't tell which one is best")])
    async def test_the_best_of_all_models(self, monkeypatch, trained, verdict):
        """On the 30 files that both have; the dataset with too few results is left out"""
        async def evaluate(request, model, dataset):
            count = {"whisper-base": 40, "whisper-large": 30}[model] if dataset == "speech" else 5
            wrong = 2 if model == "whisper-base" else 0
            files = [{"filename": f"{i}.wav", "words": 10, "word_error_rate": wrong / 10, "wrong_words": wrong + (i > 35) * 9, "missing_words": 0, "extra_words": i % 2}
                     for i in range(count)]
            return {"model": model, "dataset": dataset, "task": "transcription", "files": files, "dataset_in_training": trained}
        monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
        monkeypatch.setattr(tools, "installed_datasets", lambda: [
            {"id": "speech", "label": "Speech", "emotions": False}, {"id": "few", "label": "Few", "emotions": False}, {"id": "acted", "label": "Acted", "emotions": True}])
        monkeypatch.setattr(tools, "load_metadata", lambda *_: [])
        found = await tools.best_model(tools.Context(None), tools.ModelsOfAKind(kind="transcription"))
        assert verdict in found["verdict"] and found["all_models_of_this_kind"] == ["Whisper Base", "Whisper Large v3"]
        (row,) = found["results"]
        assert (row["files"], row["Whisper Base"], row["Whisper Large v3"], row["clearly_best"]) == (30, "25.0%", "5.0%", "Whisper Large v3")

    async def test_models_of_different_kinds_are_not_compared(self):
        """That comes first: otherwise people would be told to let both work through the dataset"""
        with pytest.raises(tools.ToolError, match="can't be compared"):
            await tools.compare_models(tools.Context(None), tools.TwoModels(first_model="wavlm", second_model="whisper-base", dataset="tess"))

    def test_the_selected_clip_gets_its_name(self):
        context = tools.Context(None, "wavlm", "tess", "a.wav")
        title, wanted = tools.understand(context, "clip_result", {"model": "wavlm", "file": "selected", "dataset": ""})
        assert title == "WavLM on a.wav" and (wanted.file, wanted.dataset) == ("a.wav", "tess")
        assert tools.understand(context, "compare_voices", {"second_file": "b.wav"})[1].second_dataset == "tess"

    async def test_layers(self, monkeypatch):
        """Of 80 clips, the layers of 60 are known"""
        async def probe_layers(request, asked):
            assert len(asked.files) == 60
            prop = {"values": ["a", "b"], "files": 60, "guessing": 0.5, "chance": 0.6, "from_sound": 0.55, "new_speakers": True}
            layers = [[{"score": score, "low": score - 0.1, "high": score + 0.1} for score in scores] for scores in ((0.5, 0.9, 0.7), (0.5, 0.55, 0.5))]
            return {"files": 60, "layer_count": 3, "properties": [{**prop, "name": "emotion", "layers": layers[0]}, {**prop, "name": "gender", "layers": layers[1]}]}
        known = 60
        monkeypatch.setattr(tools, "get_session_id", lambda _: None)
        monkeypatch.setattr(tools, "load_metadata", lambda *_: [{"filename": f"{i}.wav"} for i in range(80)])
        monkeypatch.setattr(tools, "resolve_file", lambda dataset, name, sid: name)
        monkeypatch.setattr(tools.predictions, "known_layers", lambda model, paths: [{} if i >= known else {"layers": 1} for i, _ in enumerate(paths)])
        monkeypatch.setattr(tools.probe, "probe_layers", probe_layers)
        wanted = tools.OnDataset(model="wavlm", dataset="any")
        found = await tools.layer_results(tools.Context(None), wanted)
        emotion, gender = found["properties"]
        assert (found["layers"], emotion["best_layer"], emotion["score_there"]) == (2, 1, "90.0% (range 80.0% to 100.0%)")
        assert emotion["scores_from_layer_1_to_the_last"] == "90% 70%" and gender["best_layer"].startswith("none")
        known = 10
        with pytest.raises(tools.ToolError, match="click Run"):
            await tools.layer_results(tools.Context(None), wanted)

    async def test_what_echo_does_not_have(self):
        context = tools.Context(None)
        found = await tools.use(context, "not_in_echo", tools.understand(context, "not_in_echo", {"what": "Switchboard"})[1])
        assert found["ECHO doesn't have"] == "Switchboard" and "WavLM, names emotions" in found["models"]
        with pytest.raises(tools.ToolError, match="ECHO has WavLM"):
            await tools.use(context, "not_in_echo", tools.understand(context, "not_in_echo", {"what": "wavlm"})[1])

    def test_what_is_known_about_speakers(self, monkeypatch):
        monkeypatch.setattr(tools, "load_metadata", lambda dataset: [{"gender": "female", "age": "", "accent": "unknown"}, {"gender": "", "speaker": "7"}])
        assert tools.known_about_speakers("any") == ["speaker", "gender"]

    def test_the_guide_is_found(self):
        assert guide.is_there()
        assert any("saliency" in section["text"].lower() for section in guide.look_up("saliency"))


def test_every_tool_can_be_described():
    described = tools.offered(tools.Context(None, tables={"t": pd.DataFrame()}))
    assert {d["function"]["name"] for d in described} == set(tools.TOOLS)
    assert "$" not in json.dumps(described)   # nothing that only makes sense elsewhere
    assert all(d["function"]["description"] and "title" not in d["function"]["parameters"] for d in described)
