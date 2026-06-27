from zyro_rag.rag_core import (
    CorpusDocument,
    RagEngine,
    _load_corpus_from_payload,
    corpus_to_json,
    encode_corpus_secret,
)


def make_engine():
    docs = [
        CorpusDocument(
            source="02_Leave_Policy.pdf",
            title="Leave Policy",
            page=2,
            text=(
                "Earned Leave accrues at 1.25 days per month. Employees become "
                "eligible for 15 days after completing one year of service. Sick "
                "Leave for more than 2 consecutive days requires a Medical "
                "Certificate within 3 working days of returning to work."
            ),
        ),
        CorpusDocument(
            source="06_Compensation_and_Benefits_Policy.pdf",
            title="Compensation and Benefits Policy",
            page=3,
            text=(
                "L4 Senior CTC Range is Rs. 16.0L to Rs. 26.0L per annum. "
                "Bonus Target is 10% of CTC. Group Medical Insurance covers "
                "employee, spouse, and two dependent children up to Rs. 5,00,000."
            ),
        ),
    ]
    return RagEngine(docs)


def test_policy_fact_answer_for_l4_compensation():
    result = make_engine().answer(
        "What is the CTC range and bonus target for an L4 Senior employee?",
        use_llm=False,
    )

    assert result["refused"] is False
    assert "Rs. 16.0L to Rs. 26.0L" in result["answer"]
    assert "10% of CTC" in result["answer"]


def test_out_of_scope_competitor_question_refuses():
    result = make_engine().answer(
        "Can you compare the leave policy with Zoho or Freshworks?",
        use_llm=False,
    )

    assert result["refused"] is True
    assert "provided Acrux/Zyro Dynamics HR policy documents" in result["answer"]


def test_corpus_secret_round_trip():
    docs = [
        CorpusDocument(
            source="03_Work_From_Home_Policy.pdf",
            title="Work From Home Policy",
            page=1,
            text="WFH applies to permanent employees at grade L3 and above.",
        )
    ]
    payload = encode_corpus_secret(corpus_to_json(docs))

    loaded = _load_corpus_from_payload(payload)

    assert len(loaded) == 1
    assert loaded[0].source == "03_Work_From_Home_Policy.pdf"
    assert "grade L3" in loaded[0].text
