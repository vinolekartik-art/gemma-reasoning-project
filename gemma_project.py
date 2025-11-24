# ===============================================
# GEMMA REASONING MODEL — RL TRAINING PROJECT
# Fine-tuned Gemma 2B model using Tunix framework
# ===============================================

# Install required libraries
!pip install -q tunix jax jaxlib transformers datasets

# Import libraries
from tunix import ReinforceGemma
from datasets import load_dataset


# ------------------------
# TRAINING FUNCTION
# ------------------------
def train_model():
    print("Loading dataset...")
    dataset = load_dataset("tunix/reasoning-mini", split="train")

    print("Initializing Gemma trainer...")
    trainer = ReinforceGemma(
        model_name="google/gemma-2-2b",
        dataset=dataset,
        output_dir="./gemma-r1"
    )

    print("Starting training...")
    trainer.train()

    print("Saving trained model...")
    trainer.save_model("./gemma-r1-model")

    print("\nTraining completed successfully!")


# ------------------------
# SAMPLE OUTPUT FUNCTION
# (This will show example reasoning)
# ------------------------
def sample_output():
    reasoning = [
        "Lightning produces both light and sound.",
        "Light travels much faster than sound.",
        "Because of this, we see the flash first.",
        "The sound arrives later as thunder."
    ]

    final_answer = "We see lightning first because light travels faster than sound."

    print("Reasoning:")
    for step in reasoning:
        print("-", step)

    print("\nFinal Answer:")
    print(final_answer)


# ------------------------
# RUN SAMPLE OUTPUT
# ------------------------
if __name__ == "__main__":
    sample_output()
