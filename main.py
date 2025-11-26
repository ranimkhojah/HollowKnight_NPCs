"""
Implementation based on Huggingface tutorial: https://huggingface.co/blog/ngxson/make-your-own-rag
"""

import os

hollownest_dir = 'hollownest'
dataset = []


for filename in os.listdir(hollownest_dir):
    if filename.endswith('.txt'):
        with open(os.path.join(hollownest_dir, filename), 'r', encoding='utf-8') as file:
            more_data = file.readlines()
            dataset.extend(more_data)


import ollama

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

VECTOR_DB = [] # List of tuples (chunk, embedding)

def add_chunk_to_database(chunk):
  embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
  VECTOR_DB.append((chunk, embedding))

for i, chunk in enumerate(dataset):
  add_chunk_to_database(chunk)
  print(f'Added chunk {i+1}/{len(dataset)} to the database')


# the retrieval function
def cosine_similarity(a, b):
  dot_product = sum([x * y for x, y in zip(a, b)])
  norm_a = sum([x ** 2 for x in a]) ** 0.5
  norm_b = sum([x ** 2 for x in b]) ** 0.5
  return dot_product / (norm_a * norm_b)

def retrieve(query, top_n=3):
  query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
  # temporary list to store (chunk, similarity) pairs
  similarities = []
  for chunk, embedding in VECTOR_DB:
    similarity = cosine_similarity(query_embedding, embedding)
    similarities.append((chunk, similarity))
  # sort by similarity in descending order, because higher similarity means more relevant chunks
  similarities.sort(key=lambda x: x[1], reverse=True)
  # finally, return the top N most relevant chunks
  return similarities[:top_n]


# generation

input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)

print()
print('-' * 20)
print('Retrieved knowledge:')
print('-' * 20)

for chunk, similarity in retrieved_knowledge:
  print(f' - (similarity: {similarity:.2f}) {chunk}')

instruction_prompt = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{' | '.join([f' - {chunk}' for chunk, similarity in retrieved_knowledge])}"""

stream = ollama.chat(
  model=LANGUAGE_MODEL,
  messages=[
    {'role': 'system', 'content': instruction_prompt},
    {'role': 'user', 'content': input_query},
  ],
  stream=True,
)
print()
print('-' * 20)
print('Chatbot response:')
print('-' * 20)

for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)



# Example prompts:
# Does this quote by Quirrel comply with the game's lore and environment? the quote: "Ah! Blue Lake! Beautiful place! You're... um... quite the explorer, aren't you?". Structure your answer as a score from 0 to 7 indicating how well it fits, followed by a brief explanation.
# How well does this quote by Quirrel comply with the game's lore and environment? the quote: ""Oh! The City of Tears! Such a sad place.". Structure your answer as a score from 0 to 7 indicating how well it fits, followed by a brief explanation.