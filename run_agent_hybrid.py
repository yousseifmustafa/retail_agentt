import json
import argparse
from agent.graph_hybrid import build_graph


def build_output_contract(final_state, q):
    """
    Normalize and enforce EXACT required output format.
    final_state comes already with final_contract inside it.
    We normalize fields to always exist & match grader spec.
    """

    fc = final_state.get("final_contract", {}) or {}

    return {
        "id": q.get("id", ""),
        "final_answer": fc.get("final_answer", ""),
        "sql": fc.get("sql", ""),
        "confidence": float(fc.get("confidence", 0.0)),
        "explanation": fc.get("explanation", ""),
        "citations": fc.get("citations", []),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, help="Path to input JSONL file")
    parser.add_argument("--out", required=True, help="Path to output JSONL file")
    args = parser.parse_args()

    # Build the LangGraph app
    app = build_graph()

    # Load input JSONL queries
    questions = []
    with open(args.batch, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))

    results = []

    # Process each question
    for idx, q_data in enumerate(questions):
        q = q_data["question"]
        fmt = q_data.get("format_hint", "text")

        print(f"\n[{idx + 1}/{len(questions)}] Processing: {q}")

        # Initial graph state
        initial_state = {
            "question": q,
            "format_hint": fmt,
            "iterations": 0,
            "citations": [],
            "needs_retry": False,
        }

        # Run the graph
        final_state = app.invoke(initial_state)

        # Normalize output contract to pass the grader
        output_item = build_output_contract(final_state, q_data)

        results.append(output_item)
        print(f"   -> Answer: {output_item['final_answer']}")

    # Write final JSONL output
    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print("\nDone! Output saved to:", args.out)


if __name__ == "__main__":
    main()
