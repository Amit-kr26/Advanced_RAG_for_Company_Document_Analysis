from src.followup import Standalone, standalone_question


class Rewriter:
    calls = 0

    def extract(self, system, user, schema):
        self.calls += 1
        return Standalone(question="What was Apple's net income in 2022?"), {"total_tokens": 1}


def test_only_follow_ups_are_rewritten():
    llm = Rewriter()
    history = ["What was Apple's net income in 2023?"]
    assert standalone_question(llm, "and in 2022?", history)[0].endswith("2022?")
    assert standalone_question(llm, "Who audits Tesla?", history)[0] == "Who audits Tesla?"
    assert standalone_question(llm, "and in 2022?", [])[0] == "and in 2022?"
    assert llm.calls == 1
