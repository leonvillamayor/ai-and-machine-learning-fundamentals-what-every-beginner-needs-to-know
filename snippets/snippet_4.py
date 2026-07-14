"""
Tres límites de los LLMs en producción:
  1. Ventana de contexto (se llena, "lost in the middle").
  2. Alucinaciones (fabrica hechos con convicción).
  3. Aleatoriedad por temperature (mismas instrucciones, respuestas distintas).

Requisitos:
  pip install openai>=1.30 tiktoken numpy
  export OPENAI_API_KEY="sk-..."
"""

from __future__ import annotations

import os
import statistics
from collections import Counter

import numpy as np
import tiktoken
from openai import OpenAI, BadRequestError

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4o-mini"  # barato y suficiente para el demo
ENC = tiktoken.encoding_for_model(MODEL)


def count_tokens(text: str) -> int:
    """Cuenta tokens exactos con el tokenizador del modelo."""
    return len(ENC.encode(text))


# ---------- 1. VENTANA DE CONTEXTO + "LOST IN THE MIDDLE" ----------
def demo_context_window() -> None:
    """Demuestra que pasar el límite lanza BadRequestError."""
    # 1 token ~ 4 chars en inglés; construimos un prompt creciente.
    chunk = "The grass is green. " * 500  # ~2500 tokens por bloque
    prompt = ""
    for i in range(50):
        prompt += f"\n[BLOCK {i}]\n" + chunk
    try:
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt + "\nReply OK."}],
        )
    except BadRequestError as e:
        print(f"[1] Contexto desbordado: {len(prompt)=} chars, "
              f"~{count_tokens(prompt)} tokens. Error: {e.code}")


# ---------- 2. ALUCINACIONES vs. RAG LIGERO ----------
KERNEL_FACTS = {
    "release year linux kernel": "1991",
    "first linux version": "0.01",
    "creator linux": "Linus Torvalds",
}

SYSTEM_RAG = (
    "Responde SOLO con datos de CONTEXTO. Si no aparece, di 'NO ENCONTRADO'."
)


def grounded_answer(question: str) -> str:
    """RAG mínimo en memoria: concatena los hechos relevantes como contexto."""
    context = "\n".join(f"- {k}: {v}" for k, v in KERNEL_FACTS.items())
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_RAG},
            {"role": "user",
             "content": f"CONTEXTO:\n{context}\n\nPREGUNTA: {question}"},
        ],
    )
    return resp.choices[0].message.content.strip()


def demo_hallucination() -> None:
    q = "¿En qué año Linus Torvalds lanzó la versión 9.0 del kernel de Linux?"
    base, grounded = (
        client.chat.completions.create(
            model=MODEL, temperature=0,
            messages=[{"role": "user", "content": q}],
        ).choices[0].message.content,
        grounded_answer(q),
    )
    print(f"[2] SIN RAG  : {base[:120]}...")
    print(f"[2] CON RAG  : {grounded}")


# ---------- 3. TEMPERATURE Y VARIABILIDAD ----------
def demo_temperature(n: int = 6) -> None:
    question = "Resume en una frase qué hace un sistema RAG."
    samples = []
    for t in (0.0, 0.7, 1.2):
        outs = [
            client.chat.completions.create(
                model=MODEL, temperature=t,
                messages=[{"role": "user", "content": question}],
            ).choices[0].message.content
            for _ in range(n)
        ]
        unique = len({o for o in outs})
        diversity = statistics.pstdev(
            [len(o) for o in outs]
        )  # dispersión de longitudes como proxy
        samples.append((t, unique, diversity, outs[0]))
        print(f"[3] temp={t}  únicas={unique}/{n}  std_len={diversity:.1f}")
        print(f"     ej.: {outs[0][:90]}...")


if __name__ == "__main__":
    demo_context_window()
    demo_hallucination()
    demo_temperature()