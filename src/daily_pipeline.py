"""Everything the daily job does, in order. Run: python src/daily_pipeline.py"""
import daily_update
import evaluate_predictions
import history
import model_train
import predict

STEPS = [
    ("Download prices", daily_update.main),
    ("Evaluate past predictions", evaluate_predictions.main),
    ("Test and train the model", model_train.main),
    ("Predict the next day", predict.main),
]


def sync():
    """A database problem must not stop the new predictions from being published."""
    try:
        history.sync()
    except Exception as exc:
        print(f"::warning::Supabase sync failed, will retry on the next run: {exc}")


STEPS.append(("Sync history to Supabase", sync))


def main():
    for i, (name, step) in enumerate(STEPS, start=1):
        print(f"\n=== {i}/{len(STEPS)} {name} ===", flush=True)
        step()


if __name__ == "__main__":
    main()
