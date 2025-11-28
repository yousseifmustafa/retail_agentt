# optimize_router.py
import os
import json
import random
import dspy
from dspy.evaluate import Evaluate
from dspy.teleprompt import BootstrapFewShotWithRandomSearch
from agent.dspy_signatures import Router
from Optimization_rawdata import raw_router_data
from typing import List, Tuple
from datetime import datetime


# Helper metric (your router_accuracy)
def router_accuracy(example, pred, trace=None):
    if not hasattr(example, 'classification') or not hasattr(pred, 'classification'):
        return 0.0
    expected = str(example.classification).lower().strip().strip("'\"")
    predicted = str(pred.classification).lower().strip().strip("'\"")
    return 1.0 if expected == predicted else 0.0

def evaluate_and_collect_predictions(module, dataset, metric):
    predictions = []
    correct_count = 0
    for example in dataset:
        try:
            pred = module(question=example.question)
            score = metric(example, pred)
            predictions.append({
                'question': example.question,
                'expected': example.classification,
                'predicted': pred.classification if hasattr(pred, 'classification') else 'N/A',
                'correct': score == 1.0
            })
            if score == 1.0:
                correct_count += 1
        except Exception as e:
            predictions.append({
                'question': example.question,
                'expected': example.classification,
                'predicted': f'ERROR: {str(e)}',
                'correct': False
            })
    accuracy = (correct_count / len(dataset) * 100) if len(dataset) > 0 else 0
    return {
        'predictions': predictions,
        'accuracy': accuracy,
        'correct': correct_count,
        'total': len(dataset)
    }


def save_few_shot_examples(examples: List[Tuple[str,str]], path: str):
    """
    examples: list of tuples (question, classification)
    format saved: jsonl with { "question": , "classification":  }
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q, a in examples:
            f.write(json.dumps({"question": q, "classification": a}, ensure_ascii=False) + "\n")



if __name__ == "__main__":
    print("Starting Router Optimization\n")

    # Configure LM (same as before)
    lm = dspy.LM(
        model="ollama/phi3.5",
        api_base="http://localhost:11434",
        api_key="",
        temperature=0.0
    )
    dspy.configure(lm=lm)



    # Convert to DSPy Example objects
    dataset = []
    for q, a in raw_router_data:
        ex = dspy.Example(question=q, classification=a)
        dataset.append(ex)


    # split Data (small dataset safety)
    test_set = dataset[:5]
    train_set = dataset[5:20]
    val_set   = dataset[20:]



    # Baseline evaluation using default Router()
    print("Evaluating baseline model (zero-shot)")
    base_router = Router()
    baseline_results = evaluate_and_collect_predictions(base_router, test_set, router_accuracy)
    print(f"Baseline accuracy: {baseline_results['accuracy']:.2f}%")


    # Optimization via BootstrapFewShotWithRandomSearch (teleprompter)
    print("Starting optimization (BootstrapFewShotWithRandomSearch)")
    teleprompter = BootstrapFewShotWithRandomSearch(
        metric=router_accuracy,
        max_bootstrapped_demos=5,
        num_candidate_programs=3,
        num_threads=2,
        max_labeled_demos=min(5, len(train_set)),
        max_rounds=1
    )


    try:
        optimized_router = teleprompter.compile(
            student=base_router,
            trainset=train_set,
            valset=val_set
        )
        
    except Exception as e:
        print(f"Optimization failed: {e}")
        optimized_router = None


    # Evaluate optimized router if available
    if optimized_router is not None:
        optimized_results = evaluate_and_collect_predictions(optimized_router, test_set, router_accuracy)
    else:
        optimized_results = baseline_results.copy()

    print(f"Optimized accuracy: {optimized_results['accuracy']:.2f}%")


    # Save few-shot examples used 
    few_shot_examples_path = "data/router_fewshot_examples.jsonl"
    # Pick representative few-shot examples (up to 10)
    sample_examples = [(ex.question, ex.classification) for ex in train_set[:10]]
    save_few_shot_examples(sample_examples, few_shot_examples_path)
    print(f"Saved few-shot examples to {few_shot_examples_path}")


    # Try to save the compiled router object if dspy supports .save()
    if optimized_router is not None:
        try:
            os.makedirs("data", exist_ok=True)
            compiled_path = "data/compiled_router.dspy"
            optimized_router.save(compiled_path)
            print(f"Saved compiled optimized router to {compiled_path}")
        except Exception as e:
            print(f"Could not save compiled router object: {e} -- continuing with few-shot examples file")

    # Summary printed
    improvement = optimized_results['accuracy'] - baseline_results['accuracy']
    print("="*40)
    print(f"Baseline accuracy:  {baseline_results['accuracy']:.2f}%")
    print(f"Optimized accuracy: {optimized_results['accuracy']:.2f}%")
    print(f"Improvement:        {improvement:+.2f}%")
    print("="*40)


    # Save short JSON summary for quick loads
    summary = {
        "generated_at": datetime.now().isoformat(),
        "baseline": baseline_results,
        "optimized": optimized_results,
        "improvement": improvement,
        "few_shot_examples_file": few_shot_examples_path,
        "compiled_object_path": os.path.exists("data/compiled_router.dspy") and "data/compiled_router.dspy" or None
    }
    with open("data/router_optimization_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Optimization script finished.")
