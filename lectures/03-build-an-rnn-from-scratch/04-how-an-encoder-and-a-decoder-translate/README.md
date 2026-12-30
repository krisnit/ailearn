# How an Encoder and a Decoder Translate

[Watch the video](video.mp4) (13 min 43 s) · [Read the video script](script.md) · [Back to Lecture 3](../README.md)

In [the previous video](../03-how-tanh-controls-the-hidden-state/README.md), the RNN read “ice melts” and ended with a small hidden state. This video turns that hidden state into the French sentence “la glace fond”. The calculations are worked out on the board. It covers:

1. Why one RNN that writes a French word for every English word fails.
2. The encoder, which reads the sentence, and the decoder, which writes the translation.
3. The context vector, which is all the decoder gets from the encoder.
4. What the decoder starts with, and the START signal.
5. The decoder's input weight matrix and recurrent weight matrix.
6. The output weight matrix, and how it gives every word a score, called a logit.
7. Why the decoder reads back the word it has just written.
8. All four time steps, up to END, where the decoder stops.
9. The decoder formulas, sₜ = tanh(W sₜ₋₁ + U xₜ) and logitsₜ = V sₜ.
10. How the hidden state keeps track of how much of the sentence is written.

The two 2014 designs shown in the video are from [Cho et al.](https://arxiv.org/abs/1406.1078v3) and [Sutskever et al.](https://arxiv.org/pdf/1409.3215)
