# How an encoder and a decoder translate: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. How an encoder and a decoder translate

Hello. In this video, we will see how a neural network translates a sentence, using two RNNs called an encoder and a decoder. We will follow our sentence, ice melts, until it comes out in French.

*On the board: The title. Then “ice melts” going into a box marked encoder, an arrow to a box marked decoder, and three empty places for the French words.*

## 2. Writing one word for every word

In the last video, our RNN read ice melts, and its hidden state after the last word was h2. In French, ice melts is la glace fond. La means the, glace means ice, and fond means melts. So how do we get these three words out of our network?

What is the simplest way? At every time step, the RNN reads one English word, so let it write one French word as well. But ice melts has only two words, so we get only two time steps. We need three French words, and there is no time step left for the third.

Even when the number of words is the same, the order can be different. Red car in French is voiture rouge, which is car red. So at the first time step, the network has read only red, but it already has to write the word for car. It can't, because it hasn't read car yet.

*On the board: “ice melts” with “la glace fond” under it. Lines join ice to glace and melts to fond, and la has no partner and is labelled “the”. Then two time steps, ice in and la out, melts in and glace out, and fond is left over with a question mark. Then “red car” above “voiture rouge” with the lines crossing, and time step 1 with red in and a question mark where voiture should come out.*

## 3. The encoder and the decoder

Both problems have the same cause. We made the network write one French word each time it read one English word. Think of an interpreter who translates a speech. The interpreter listens to the full sentence first, and only then says it in the other language.

So let's do the same, and split the work into two stages. First read the whole English sentence, and then write the French one. These are two different jobs with two different sets of words. So we use two RNNs, and each one has its own weights.

The RNN that reads is called the encoder, and the RNN that writes is called the decoder. The number of words is no longer a problem, because the decoder can take as many time steps as it needs. This design was published for translation in 2014, by two different research teams.

*On the board: An interpreter with headphones, listening and then speaking. Then two boxes. The encoder has two time steps, ice and melts, and is labelled “reads English, 2 time steps”. The decoder is labelled “writes French, as many time steps as it needs”. Under each box is “its own U and W”. At the bottom, “2014, Cho et al. and Sutskever et al.”*

## 4. The context vector

We have already built the encoder. It is the RNN from the last two videos, which read ice and then melts. Now it has finished, so what should it give to the decoder?

The decoder never sees the English words. So it has to be given something that carries the whole sentence, and we already have that. It is h2, the last hidden state, which carries melts and something of ice. This vector, passed from the encoder to the decoder, is called the context vector. In our network, it is 0.59, 0.59.

Everything the decoder knows about the English sentence is in this one vector. Two numbers are enough for our two words. But in a long sentence, every word has to share the same few numbers, and the early words get lost. So real networks use much bigger vectors. One of those 2014 networks used 8,000 numbers.

*On the board: The encoder as a strip, h0, ice, h1 = 0.29, 0.20, melts, h2 = 0.59, 0.59. The column h2 is copied across to the decoder and labelled “context vector = h2”. The English words stop at a wall in front of the decoder. Below, “ours: 2 numbers” beside “Sutskever et al., 2014: 8,000 numbers”.*

## 5. What the decoder starts with

Now let's go into the decoder. It is an RNN too, so at every time step it needs two things, a previous hidden state and an input.

At its first time step, it has no previous hidden state of its own. This is where the context vector goes in. The encoder started from zeros because it had read nothing. The decoder starts from the context vector, so it already carries the sentence before it writes a word. We will write the decoder's hidden states as s, so that we don't mix them up with h. So s0 is the context vector.

What about the input? The encoder's input was the next English word. The decoder's input is the French word it wrote just before, and we will soon see why. But at the first time step, it hasn't written anything. So we give it a special signal called START, which only means begin writing.

*On the board: The decoder box with two arrows going in, “previous hidden state” and “input”. The encoder's h0 = 0, 0 beside the decoder's s0 = h2 = 0.59, 0.59. Then a row of four time steps, with s0 going in at the left. The input of the first is START, and the inputs of the others are labelled “the word it just wrote”.*

## 6. The decoder's input weight matrix

So the decoder can get four different inputs, START, la, glace and fond. Each one needs a one-hot vector, now with four places. START is the first place, la is the second, and then glace and fond.

Our hidden state has two numbers, so every input needs an embedding of two numbers. These embeddings are the four columns of the decoder's input weight matrix, just as we saw with the encoder.

Where do the values come from? We trained the encoder and the decoder together on one example, ice melts and its translation, la glace fond. The weights began as random numbers, and even the first word came out wrong. So all of them were changed a little, 4,000 times, and each change brought the output closer to the right translation. When we finish the theory, we will run this training ourselves in Google Colab. For now, let's follow the trained network.

START has its 1 in the first place, so it picks the first column. Its embedding is 0.7 and minus 0.7.

*On the board: The four one-hot vectors as columns, labelled START, la, glace and fond. Then the decoder's input weight matrix with its columns labelled, first filled with random numbers, with “ice melts → la glace fond” beside it and “changed a little, 4,000 times”, and then with the trained values, rows 0.7, −0.4, −0.4, 0.4 and −0.7, −0.4, 0.4, 0.4. A small label says “coming up: train it in Google Colab”. Then the matrix times the one-hot vector of START, with the 1 picking out the first column and both sums written out, 0.7 × 1 + (−0.4) × 0 + (−0.4) × 0 + 0.4 × 0 = 0.7 and −0.7 × 1 + (−0.4) × 0 + 0.4 × 0 + 0.4 × 0 = −0.7. The result is labelled “embedding of START”.*

## 7. The decoder's first hidden state

Next comes the decoder's recurrent weight matrix, which is two by two as before. Its first row is 0 and 1.5. Because of the 0, the first number of the previous hidden state adds nothing, and only the second one counts. The second row is minus 1.6 and 0. There, only the first number counts, and its sign gets flipped. In a few minutes, we will see what these weights do for the translation.

Now we multiply this matrix by s0, the context vector. The rest is the same as in the encoder. We add the embedding of START, and then each number goes through tanh. This gives the decoder's first hidden state, s1, which is 0.92, minus 0.93.

*On the board: The decoder's recurrent weight matrix, rows 0, 1.5 and −1.6, 0, times s0 = 0.59, 0.59, with arrows for the current row. Beside the first row, “new 1st number = 0 × previous 1st number + 1.5 × previous 2nd number”, and the same for the second row. The sums are 0 × 0.59 + 1.5 × 0.59 = 0.885 ≈ 0.89 and −1.6 × 0.59 + 0 × 0.59 = −0.944 ≈ −0.94, labelled “recurrent weight matrix × s0”. Then plus the embedding of START, 0.89 + 0.7 = 1.59 and −0.94 − 0.7 = −1.64. Then tanh(1.59) = 0.92 and tanh(−1.64) = −0.93, labelled “s1”.*

## 8. The output weight matrix

So we have s1, but it is just two numbers, and we need a word. The decoder can choose la, glace or fond. It also needs a way to say that the sentence is finished, or it would go on writing forever. So we give it one more choice, called END.

How can it choose one of these four using s1? It gives each of them a score, which says how well that word fits the hidden state. The highest score wins. These scores are called logits. A logit can be any number, even a negative one, so it means something only next to the other logits.

To get four logits from two numbers, we need another matrix. Each logit has to look at both numbers of s1, so each choice needs two weights. That makes four rows, one for each choice, and two columns. This is called the output weight matrix, and we write it as V.

So the decoder has three weight matrices. U brings in the input word, and W brings in the previous hidden state. V turns the new hidden state into logits.

In the real world, the decoder knows far more words. One of those 2014 networks could write 80,000 different French words, so it needed a logit for every one of them.

*On the board: s1 = 0.92, −0.93 with a question mark, and the four choices la, glace, fond and END. Then four empty boxes labelled “logits”, joined to the two numbers of s1, with “any number, + or −” and “compare them, the highest wins”. Then the output weight matrix, V, with its rows labelled la, glace, fond and END, and the values 2.0, −2.0, then −1.9, −1.9, then −1.9, 1.9, then 1.9, 1.9. Then one time step as a chain, input word → U, previous hidden state → W, both into the new hidden state, then → V → logits. Below, “real world: 80,000 words, 80,000 rows”.*

## 9. Calculating the logits

Let's calculate the logit for la. We multiply its row in the output weight matrix by s1, and we get 3.70.

Why is it so high? Look at the signs. The row for la is positive and then negative, and so is s1. When the signs match, both products are positive, and they add up. So each row is like a description of the hidden state that its word is waiting for.

The row for fond has exactly the opposite signs, so both products are negative, and its logit is minus 3.52. For glace and END, only one of the two signs matches. So their two products almost cancel, and both logits are close to zero.

The highest logit is for la, so the decoder chooses la and writes it.

But did the context vector have any say in this? Let's change it and see. Suppose the encoder had read another sentence and given us minus 0.59, minus 0.59. The weights and START are the same. But now s1 comes out as minus 0.18, 0.24, and the highest logit is for fond. So the first word really does depend on what the encoder read.

*On the board: The output weight matrix, V, times s1, with arrows for the current row. The four sums are written out, la 2.0 × 0.92 + (−2.0) × (−0.93) = 1.840 + 1.860 = 3.70, glace −1.9 × 0.92 + (−1.9) × (−0.93) = −1.748 + 1.767 = 0.02, fond −1.9 × 0.92 + 1.9 × (−0.93) = −1.748 − 1.767 = −3.52, END 1.9 × 0.92 + 1.9 × (−0.93) = 1.748 − 1.767 = −0.02. Beside each row, its two signs next to the signs of s1, with ticks where they match. The column of results is labelled “logits”. 3.70 is ringed, and la goes into the first empty place. Then a second slide, “A different context vector”, with s0 = −0.59, −0.59. The sums are 1.5 × (−0.59) + 0.7 = −0.885 + 0.7 = −0.185 and −1.6 × (−0.59) − 0.7 = 0.944 − 0.7 = 0.244, and tanh gives s1 = −0.18, 0.24. The logits are la −0.36 − 0.48 = −0.84, glace 0.342 − 0.456 = −0.11, fond 0.342 + 0.456 = 0.80, END −0.342 + 0.456 = 0.11, and 0.80 is ringed.*

## 10. Feeding the word back in

Now the decoder needs the second word. It carries s1 to the next time step, just as any RNN carries its hidden state. And its input is la, the word it has just chosen.

But the decoder chose la itself, so why do we have to tell it? Look at the order in which things happened. First we calculated s1, then we got the logits from it, and only after that la was chosen. So the choice is not part of s1.

And the next word depends on that choice. You eat can be tu manges or vous mangez in French, and both are right. If the decoder chose tu, the next word must be manges, and if it chose vous, it must be mangez. That is why the chosen word always goes back in as the next input.

In our sentence, la picks the second column of the input weight matrix. The rest is the calculation we did for START, and s2 comes out as minus 0.95, minus 0.95. Which word is waiting for two negative numbers? It is glace, and its logit is 3.61, the highest of the four. So the second word is glace.

*On the board: The first time step as a chain, START → s1 → logits → la, with “s1 is ready” marked before “la is chosen”. Then “you eat” splitting into tu → manges and vous → mangez. Then an arrow from la, just written, back to the input of the second time step. Then the full calculation, with the embedding of la −0.4, −0.4. The recurrent weight matrix × s1 is 1.5 × (−0.93) = −1.395 and −1.6 × 0.92 = −1.472. The sums are −1.395 − 0.4 = −1.795 and −1.472 − 0.4 = −1.872. Then tanh gives s2 = −0.95, −0.95. Then the output weight matrix × s2 with every sum, la −1.90 + 1.90 = 0, glace 1.805 + 1.805 = 3.61, fond 1.805 − 1.805 = 0, END −1.805 − 1.805 = −3.61. 3.61 is ringed, and glace goes into the second place.*

## 11. Finishing the sentence

At the third time step, the input is glace, and s3 comes out as minus 0.95, 0.96. This matches the row for fond, so the decoder writes fond.

Our sentence is complete now, but the decoder doesn't know that yet. So it goes on to a fourth time step, with fond as the input. This time s4 is 0.95, 0.96, and both numbers are positive. That is the row for END, so the decoder stops.

So here is our answer, la glace fond. While it was translating, nobody told the decoder how many words to write. It stopped when END got the highest logit. That is how two English words could become three French words.

*On the board: Time step 3 in full, 1.5 × (−0.95) = −1.425 and −1.6 × (−0.95) = 1.52, plus the embedding of glace −0.4, 0.4, gives −1.825 and 1.92, and tanh gives s3 = −0.95, 0.96. The logits are la −3.82, glace −0.02, fond 3.63, END 0.02. Time step 4 in full, 1.5 × 0.96 = 1.44 and −1.6 × (−0.95) = 1.52, plus the embedding of fond 0.4, 0.4, gives 1.84 and 1.92, and tanh gives s4 = 0.95, 0.96. The logits are la −0.02, glace −3.63, fond 0.02, END 3.63. Every sum for the logits is written out. Then the whole chain, encoder with 2 time steps and decoder with 4, and la glace fond in the three places.*

## 12. The decoder formulas

We did the same calculation at all four time steps, so let's write it as formulas. The hidden state has the same formula as the encoder, with s in place of h. So s at time step t is tanh of W times the previous s, plus U times the input. The bias is left out, because our small network works without one. The letters are the same, but the values are the decoder's own.

Then there is one more formula that the encoder doesn't have. The logits are V times the hidden state. The encoder only reads, so it has nothing to score.

*On the board: Two columns. On the left, the encoder, hₜ = tanh(W hₜ₋₁ + U xₜ), with W rows 0.2, 0.1 and 0.2, 0.1, and U rows 0.3, 0.6 and 0.2, 0.6. On the right, the decoder, sₜ = tanh(W sₜ₋₁ + U xₜ) and logitsₜ = V sₜ, with the decoder's values of W, U and V. Each letter is labelled with its name, and s0 = h2 joins the two columns.*

## 13. How the decoder keeps its place

The formula is the same at every time step, so how did the decoder know it was time for la, then glace, then fond? Let's draw its hidden states as points. The first number goes across, and the second number goes up.

s0, the context vector, is at the top right. s1 is at the bottom right, which is the corner for la. s2 is at the bottom left, for glace. s3 is at the top left, for fond. And s4 is back at the top right, for END. s0 was in that corner too, but we never score s0, because the decoder writes only after it reads START.

So at every time step, the hidden state moves to the next corner. This is the work of those strange weights in the recurrent weight matrix. They swap the two numbers and flip the sign of one, and that is a quarter turn. 1.5 and 1.6 also stretch the numbers, so the point goes close to the corner, and tanh keeps it below 1. The word we feed back pushes in the same direction. So the hidden state also keeps track of how much of the sentence is written.

Our network learned only this one sentence, so it always goes around the same way. A real one learns from millions of sentences. There, a different sentence gives a different context vector, and that leads the decoder to different words.

*On the board: Two axes, “first number of s” and “second number of s”, from −1 to 1. The corners are labelled la (+, −), glace (−, −), fond (−, +) and END (+, +). The points s0 (0.59, 0.59), s1 (0.92, −0.93), s2 (−0.95, −0.95), s3 (−0.95, 0.96) and s4 (0.95, 0.96) are placed one by one, with an arrow from each to the next. Beside it, the recurrent weight matrix with rows 0, 1.5 and −1.6, 0, and (a, b) becoming (1.5b, −1.6a), labelled “swap, and flip one sign”. Then the embeddings of START, la, glace and fond as four small arrows, each pointing to the next corner. Then “trained on 1 sentence” beside “real world, 12 million sentences”.*

## 14. What comes next

So our network can translate now, and it writes la because its logit is 3.70. But how sure is it about that word? We will learn how to turn logits into percentages in the next video, with a function called softmax.

*On the board: The four logits, 3.70, 0.02, −3.52 and −0.02, with “how sure?” beside 3.70. Then “Next video: softmax”.*
