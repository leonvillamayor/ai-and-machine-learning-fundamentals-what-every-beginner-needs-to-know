# Ejemplo con el tokenizer de OpenAI (vista conceptual)
from tiktoken import encoding_for_model
enc = encoding_for_model("gpt-4o")
tokens = enc.encode("El paciente tiene fiebre")
# -> [976, 30487, 1366, 39831, 37168]  (IDs numéricos)