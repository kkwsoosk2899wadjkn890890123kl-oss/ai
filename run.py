import torch
from simplified_llm.tokenizer import Tokenizer
from simplified_llm.model import LanguageModel

# Hyperparameters for the model
# These are small for demonstration purposes.
# A real model would have much larger values.
BATCH_SIZE = 4
BLOCK_SIZE = 8
N_EMBED = 32
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.2
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Dummy corpus to create a vocabulary
# In a real scenario, you would load a large text file.
corpus = """
This is a small corpus of text.
It is used to build the vocabulary for our character-level tokenizer.
The model will learn to generate text that looks like this.
"""

def main():
    """
    Main function to run the model generation.
    """
    # Create and train the tokenizer
    tokenizer = Tokenizer(corpus)
    vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary: {''.join(tokenizer.chars)}")
    print("-" * 20)

    # Instantiate the model
    model = LanguageModel(
        vocab_size=vocab_size,
        n_embed=N_EMBED,
        block_size=BLOCK_SIZE,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT
    )
    model.to(DEVICE)

    # Create a starting prompt
    # The prompt should be a tensor of token IDs.
    # We'll start with a single newline character, which is tokenized and sent to the model.
    start_char = '\n'
    prompt_tokens = tokenizer.encode(start_char)
    prompt_tensor = torch.tensor(prompt_tokens, dtype=torch.long, device=DEVICE).unsqueeze(0)

    # Generate text
    print("Generating text from a single newline character...")
    generated_tokens_tensor = model.generate(idx=prompt_tensor, max_new_tokens=100)

    # Decode the generated tokens
    generated_tokens = generated_tokens_tensor[0].tolist()
    generated_text = tokenizer.decode(generated_tokens)

    print(generated_text)

if __name__ == "__main__":
    main()
