import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def generate_text(prompt, max_length=50):
    """
    Generates text using the GPT-2 model.
    """
    # Load pre-trained model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")

    # Encode the prompt
    inputs = tokenizer(prompt, return_tensors="pt")

    # Generate text
    # The generate function can be customized with many parameters.
    # For this example, we'll keep it simple.
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_return_sequences=1,
        pad_token_id=tokenizer.eos_token_id  # Set pad_token_id to eos_token_id for open-end generation
    )

    # Decode the output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return generated_text

if __name__ == "__main__":
    # The prompt for the model
    input_prompt = "The meaning of life is"

    print(f"Prompt: {input_prompt}")
    print("-" * 20)

    # Generate the text
    result = generate_text(input_prompt)

    print("Generated Text:")
    print(result)
