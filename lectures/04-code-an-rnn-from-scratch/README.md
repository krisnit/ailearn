# Code an RNN from Scratch

[Watch the video](video.mp4) (7 min 36 s) · [Open the notebook in Google Colab](https://colab.research.google.com/github/krisnit/ailearn/blob/main/lectures/04-code-an-rnn-from-scratch/code-an-rnn-from-scratch.ipynb) · [Read the video script](script.md)

In this video, we write the encoder and the decoder from [Lecture 3](../03-build-an-rnn-from-scratch/README.md) in PyTorch, one line at a time. The example is still "ice melts". It covers:

1. Giving every English and French word a number.
2. The encoder: its embedding table, its weights, and the loop that updates the hidden state.
3. Running the encoder to get the context vector.
4. The decoder: the same parts, and the output weights that give the logits.
5. Running one time step of the decoder.
6. A translate function that feeds each chosen word back in until END.
7. Why the answer comes out as "fond glace la": the weights are still random, and training comes next.

The notebook has the same code as the video. This repository is private, so Colab asks you to sign in to GitHub the first time you open it.
