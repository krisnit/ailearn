# Lecture 4: Code an RNN from Scratch

[Open the notebook in Google Colab](https://colab.research.google.com/github/krisnit/ailearn/blob/draft/lecture-4-notebook/lectures/04-code-an-rnn-from-scratch/code-an-rnn-from-scratch.ipynb) · [Read it here](code-an-rnn-from-scratch.ipynb)

In Lecture 3, we translated “ice melts” into “la glace fond” by hand. In this notebook, we write the same encoder and decoder in Python, using only NumPy. It covers:

1. Matrix multiplication in NumPy.
2. One-hot vectors, weight matrices and embeddings.
3. One time step of an RNN, and the encoder.
4. Logits, softmax and the decoder.
5. Why the translation is wrong with random weights, and right with trained weights.
