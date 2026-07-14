import dspy

class RAG(dspy.Module):
    def __init__(self, num_chunks=5):
        super().__init__()
        self.retrieve = dspy.Retrieve(k=num_chunks)
        self.generate = dspy.ChainOfThought("question, context -> answer")

    def forward(self, question):
        context = self.retrieve(question).passages
        return self.generate(question=question, context=context).answer