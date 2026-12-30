# How tanh Controls the Hidden State

[Watch the video](video.mp4) (13 min 17 s) · [Read the video script](script.md) · [Back to Lecture 3](../README.md)

In [the previous video](../02-how-an-rnn-remembers/README.md), the hidden state of an RNN grew from 1 to more than 3,300 and a new word was lost. This video fixes that, and tests the fix with the same new word. Every calculation is worked out on the board. It covers:

1. Why cutting the hidden state off at 1, which is called clipping, still loses the new word.
2. What a better function has to do.
3. How a fraction made from two positive numbers always stays between −1 and 1.
4. How powers turn one number into the two numbers this fraction needs.
5. Why tanh uses e and not 2 or 10.
6. tanh of 1.5 and 5 worked out in full, and the tanh curve.
7. Where tanh goes in the hidden state formula, hₜ = tanh(W hₜ₋₁ + U xₜ + b).
8. The same network with tanh, where the hidden state settles at 0.86 and a new word clearly changes it.
9. Reading “ice melts” again, to check that the network still remembers ice.
