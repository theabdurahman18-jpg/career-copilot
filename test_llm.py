"""Day 1 smoke test. Run from the project root:  python test_llm.py"""
from src.llm import ask, ask_json

print("Plain reply:")
print(ask("In one sentence, what is RAG in AI?"))

print("\nJSON reply:")
print(ask_json('List 3 skills needed for a data science intern as {"skills": [...]}'))
