# Lecture 3, video 2: How an RNN Remembers

[Watch the video](video.mp4) (11 min 38 s) · [Read the video script](script.md) · [Back to Lecture 3](../README.md)

This video builds the memory of a recurrent neural network (RNN) and makes it read the sentence “ice melts”, with every sum worked out on the board. It covers:

1. Why reading a sentence needs a memory, and why an ordinary neural network has none.
2. How a word becomes a one-hot vector, and then a pair of numbers from the input matrix.
3. Where the numbers in the matrix come from: training.
4. What goes wrong without a memory. After “melts”, the network can't say what is melting.
5. The hidden state, h0, h1 and h2, worked out word by word.
6. The memory matrix, which decides how much of the old memory to keep.
7. The one line that does all of it, new h = W × old h + U × x, and the bias b that most books add.
8. How the memory can grow too big, which is the problem tanh solves in the next video.
