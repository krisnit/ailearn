# Lecture 3, video 2: How an RNN Remembers

[Watch the video](video.mp4) (15 min 9 s) · [Read the video script](script.md) · [Back to Lecture 3](../README.md)

This video builds a small recurrent neural network (RNN) and follows one question, “what is melting?”, as it reads the sentence “ice melts”. Every calculation is worked out on the board. It covers:

1. Why a network needs a memory to answer the question, and why an ordinary neural network forgets.
2. How a word becomes a one-hot vector, and then an embedding from the input weight matrix.
3. How training finds the weights in a matrix.
4. Why the network can't say what is melting when it only has the embedding of “melts”.
5. The hidden state, h0, h1 and h2, calculated one time step at a time.
6. Why embeddings can't simply be added up over 50 words, and how the recurrent weight matrix fixes it.
7. The hidden state formula, hₜ = W hₜ₋₁ + U xₜ, and weight sharing.
8. Why the formula needs a bias, compared with a taxi fare that starts at 50 rupees.
9. How the hidden state can grow too big, which is the problem tanh solves in the next video.
