

MAX_REQUESTS_PER_FILE = 50_000
MAX_FILE_SIZE_BYTES = 190 * 1024 * 1024  # stay under the 200MB cap with margin

INPUT_PRICE_PER_M = 0.05
OUTPUT_PRICE_PER_M = 0.40
CACHE_DISCOUNT = 0.90
BATCH_DISCOUNT = 0.50

def compute_cost(input_tokens, cached_tokens, output_tokens):
    uncached = input_tokens - cached_tokens
    input_cost = (uncached * INPUT_PRICE_PER_M / 1_000_000
                  + cached_tokens * INPUT_PRICE_PER_M * (1 - CACHE_DISCOUNT) / 1_000_000)
    output_cost = output_tokens * OUTPUT_PRICE_PER_M / 1_000_000
    return round((input_cost + output_cost) * BATCH_DISCOUNT, 4)