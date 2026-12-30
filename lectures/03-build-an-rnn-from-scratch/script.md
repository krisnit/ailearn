# Lecture 3 video script

The narration of the first, full-length video, with a note on what each part showed on the whiteboard. Shorter videos are replacing it.

## 1. Two words in, three words out

Take a short English sentence, ice melts. In French it becomes la glace fond. Two words went in and three came out, because French needs a word for the. A computer cannot read either sentence, because it can only work with numbers. So something has to turn the English words into numbers, calculate with them, and turn the result back into French words. A recurrent neural network, or RNN, can do that. It reads one word at a time and carries a memory from each word to the next. This one is small enough to follow every number inside it, from ice to fond.

*On the board: “ice melts” and “la glace fond” with an ice cube that melts, and lines joining the matching words. “the” is written under “la”. Then the path from words to numbers to a calculation to words, and an RNN box with its memory arrow.*

## 2. Vectors and matrices

An RNN keeps its numbers in two kinds of container. The first is a vector, which is a list of numbers in a fixed order. This one holds 5, 1 and 8, written as a column. The order matters, so 8, 1, 5 would be a different vector. The second container is a matrix, which is a grid of numbers. Its rows run across, and its columns run down. This matrix has two rows and three columns, so it is called a 2 by 3 matrix. The 7 sits in row one, column three. Our vector can also be seen as a matrix with a single column, so its size is 3 by 1.

*On the board: the vector 5, 1, 8 as a column, with 8, 1, 5 beside it and a “not the same” sign. Then the 2 × 3 matrix. Its rows and columns are marked as they are named, and the 7 is circled. Last, “3 × 1” is written under the vector.*

## 3. Adding vectors

Two vectors of the same size are added position by position. Take the vector 1, 4 and add the vector 2, 3. At the top, 1 plus 2 is 3. At the bottom, 4 plus 3 is 7. The answer is the vector 3, 7. An RNN adds like this when it joins a new word to its memory.

*On the board: the two columns with a plus sign between them. The top pair is ringed in one colour and the bottom pair in another. The sums 1 + 2 and 4 + 3 are written in full, then the answer.*

## 4. Multiplying a matrix by a vector

Multiplying a matrix by a vector is the calculation an RNN repeats most often. This matrix has 1 and 2 in its first row, and 3 and 4 in its second row. The vector holds 5 and 6. Start with the first row. Its first number is multiplied by the first number of the vector, so 1 times 5 is 5. Its second number is multiplied by the second, so 2 times 6 is 12. Add them, and 5 plus 12 is 17. That is the first number of the answer. The second row works the same way. 3 times 5 is 15, 4 times 6 is 24, and together they make 39. So the vector 5, 6 went in, and the vector 17, 39 came out. Each row gave one number of the answer. The numbers in a row decide how much each input counts. In the first row the 6 is multiplied by 2 and the 5 only by 1, so the 6 counts twice as much. If you change the numbers in the matrix, the same input gives a different answer. Now multiply the same matrix by the vector 1, 0. In the first row, 1 times 1 plus 2 times 0 is 1. In the second row, 3 times 1 plus 4 times 0 is 3. The answer is 1, 3, and that is the first column of the matrix. So a vector with a single 1 in it picks out one column.

*On the board: the matrix, the vector and an empty answer column. Numbers that are multiplied together are drawn in the same colour, first for row one and then for row two. Each multiplication and each addition is written in full. A second board shows the same matrix times 1, 0 with both rows worked out, and a ring around the first column.*

## 5. The hidden state

The memory of an RNN is also a vector, and it is called the hidden state. It is called hidden because it stays inside the network. We put words in and get words out, but we are never shown this vector. Before the first word it is all zeros, because nothing has been read yet. Then the RNN reads ice, combines it with those zeros, and makes a new hidden state. This one replaces the old one and carries something about ice. Next it reads melts, combines it with the hidden state left by ice, and makes another. Now the hidden state carries something about both words. Ours holds two numbers in one column, so its size is 2 by 1. It keeps that size however long the sentence is.

*On the board: a column 0, 0, then an RNN box with “ice” going in, then a new column, then an RNN box with “melts” going in, then the last column. The columns are filled as they are described. “2 × 1” is written under the last one.*

## 6. The encoder and the decoder

Our two sentences have different lengths, so the network cannot simply write one French word for every English word it reads. The work is split between two RNNs instead. The first is called the encoder. It reads ice, then melts, and writes nothing. The second is called the decoder, and it writes the French words one at a time. The only thing that passes between them is the last hidden state of the encoder. A human interpreter works in a similar way, listening to the whole sentence first and only then speaking. The decoder needs a signal to begin, so its first input is a signal called START. From START it writes la. Then la goes in, and it writes glace. Glace goes in, and it writes fond. Fond goes in, and it chooses a signal called END, so it stops. Two teams published this design for translation in 2014.

*On the board: two encoder boxes with “ice” and “melts” going in, then an arrow marked “last hidden state” to the decoder. An interpreter listens and then speaks. The four decoder boxes are drawn one by one. Each word comes out at the top and is fed into the next box, until END.*

## 7. The weight matrices

Which words come out depends on a set of numbers called weights. A weight is a number that the network can change while it learns, so it is also called a trainable parameter. The weights are kept in matrices, and our network has five of them. The encoder has an input matrix, which turns an English word into two numbers for the memory. It also has a memory matrix, which turns the old hidden state into two numbers. Each is 2 by 2, so each holds four weights. The decoder has its own input matrix. It can read four items, START, la, glace and fond, so it needs four columns and holds eight weights. Its own memory matrix holds four more. The last one is the output matrix, which gives a score to every item the decoder can choose. Those items are la, glace, fond and END, so it has four rows and two columns, which makes eight weights. Add 4, 4, 8, 4 and 8, and the whole network has 28 weights. One of the translators published in 2014 had 384 million. Many networks also use a bias, which is a trainable number added after the multiplying. A bias of 0.1 would turn 0.68 into 0.78. Our network was trained without one.

*On the board: one weight with an up and down arrow. Then the five matrices drawn as real grids with empty cells, each with its rows, its columns, its name and its number of weights. The sum 4 + 4 + 8 + 4 + 8 = 28 follows. Last, 0.68 + 0.10 = 0.78 for the bias.*

## 8. The encoder reads ice

Now ice can go into the encoder. A matrix can only multiply numbers, so each word becomes a vector with one place for every word the encoder knows. It has a 1 in its own place and a 0 everywhere else, and this is called a one-hot vector. So ice is 1, 0 and melts is 0, 1. The input matrix has 0.3 and 0.6 in its first row, and 0.2 and 0.6 in its second. Multiply it by the vector for ice. In the first row, 0.3 times 1 plus 0.6 times 0 is 0.3. In the second row, 0.2 times 1 plus 0.6 times 0 is 0.2. The single 1 picked out the first column, so that column holds the weights for ice. The memory matrix has 0.2 and 0.1 in both of its rows. It multiplies the old hidden state, which is still 0, 0. So 0.2 times 0 plus 0.1 times 0 is 0, and the second row gives 0 as well. Then the two results are added. 0.3 plus 0 is 0.3, and 0.2 plus 0 is 0.2. The last thing to do is to squash each number with a function called tanh. It takes any number and gives back one between minus 1 and 1. A small number hardly changes, so 0.3 becomes 0.29. A large number is held back, so 5 becomes 0.9999. The memory goes round again at every word, and without this limit its numbers could keep growing. So 0.3 becomes 0.29 and 0.2 stays about 0.2, and that is the hidden state after ice.

*On the board: the one-hot vectors for both words, with one place labelled for each word. Then the input matrix times “ice”, the memory matrix times 0, 0, and the addition, with every multiplication written out. A second board draws the tanh curve between −1 and 1, marks 0.3 and 5 on it, and shows 0.3, 0.2 becoming 0.29, 0.20.*

## 9. The encoder reads melts

Next the encoder reads melts, which is the vector 0, 1. In the first row, 0.3 times 0 plus 0.6 times 1 is 0.6. In the second row, 0.2 times 0 plus 0.6 times 1 is also 0.6. This time the 1 picked out the second column. The old memory is not empty any more. It is 0.29 and 0.2, and the memory matrix multiplies it. In the first row, 0.2 times 0.29 plus 0.1 times 0.2 is about 0.08. The second row has the same weights, so it also gives 0.08. That 0.08 is what remains of ice while the network reads melts. Now add the two results. 0.6 plus 0.08 is 0.68, at the top and at the bottom. Squash them, and both become 0.59. This is the last hidden state of the encoder, and it is all that the decoder will know about the English sentence.

*On the board: the whole step written out in the same layout as before. The input matrix times “melts”, the memory matrix times 0.29, 0.20, the addition and the squashing. The 0.08s are marked “what is left of ice”. The result 0.59, 0.59 goes to the decoder.*

## 10. The decoder reads START

The decoder does the same kind of calculation with its own two matrices. Its old memory is 0.59, 0.59, and its first word is START. START is the first of the four items it can read, so its vector is 1, 0, 0, 0. It picks out the first column of the input matrix, which holds 0.7 and minus 0.7. All the other columns are multiplied by 0. The memory matrix has 0 and 1.5 in its first row, and minus 1.6 and 0 in its second. In the first row, 0 times 0.59 plus 1.5 times 0.59 is 0.89. In the second row, minus 1.6 times 0.59 plus 0 times 0.59 is minus 0.94. Now add the two results. 0.7 plus 0.89 is 1.59. Minus 0.7 minus 0.94 is minus 1.64. After squashing, the hidden state is 0.92 and minus 0.93.

*On the board: the 2 × 4 input matrix with its columns named START, la, glace and fond, times the vector 1, 0, 0, 0. All four multiplications of each row are written out. Then the memory matrix, the addition and the squashing, each in full.*

## 11. From memory to scores

Those two numbers are still only memory, and nobody can read a French word in them. The output matrix turns them into scores, and each of its four rows gives the score of one item. The row for la holds 2 and minus 2. 2 times 0.92 is 1.84, and minus 2 times minus 0.93 is 1.86, because two minuses multiply to a plus. Together they make 3.7. The row for glace holds minus 1.9 and minus 1.9. That gives minus 1.75 plus 1.77, which is 0.02. The row for fond holds minus 1.9 and 1.9. That gives minus 1.75 minus 1.77, which is minus 3.52. The row for END holds 1.9 and 1.9. That gives 1.75 minus 1.77, which is minus 0.02. These raw scores are called logits. La has the highest one, because its row has the same signs as the hidden state, a plus and then a minus. The other items have their own patterns. Glace is minus, minus. Fond is minus, plus. END is plus, plus. Two numbers can make four patterns of plus and minus, one for each item. This is why a hidden state of two numbers is enough for this network.

*On the board: the 4 × 2 output matrix with its rows named, times 0.92, −0.93. Each row is worked out in full with matching colours, and its logit is written at the end. A second board shows the four sign patterns beside their items, with la matched to the hidden state.*

## 12. Softmax

A score of 3.7 does not tell us how sure the network is. We need chances, which are never negative and add up to 100 percent. Dividing each score by the total will not give us that. The four scores add up to only 0.18, so la would get more than 2,000 percent, and fond would get a negative chance. A function called softmax solves this by making every score positive first. It uses a fixed number called e, which is about 2.718, and raises it to the power of each score. For la, e to the power 3.7 is 40.45. For glace, e to the power 0.02 is 1.02. For fond, e to the power minus 3.52 is 0.03, which is tiny but still positive. For END, e to the power minus 0.02 is 0.98. Add all four, and the total is 42.48. Now divide each one by that total. 40.45 divided by 42.48 is 0.952, so la has a chance of 95.2 percent. 1.02 divided by 42.48 gives glace 2.4 percent. 0.03 divided by 42.48 gives fond 0.1 percent. 0.98 divided by 42.48 gives END 2.3 percent. The decoder picks the highest chance, so it writes la.

*On the board: the failed attempt first, with the total 0.18 and the impossible results crossed out. Then a table with a row for each item. It is filled column by column with the logit, e to that power, the division and the chance, and bars show the four chances.*

## 13. The decoder reads la

That hidden state, 0.92 and minus 0.93, is now the old memory, and la is the next input. La is the second item the decoder can read, so its vector is 0, 1, 0, 0. It picks out the second column, which is minus 0.4 and minus 0.4. The memory matrix comes next. In the first row, 0 times 0.92 plus 1.5 times minus 0.93 is minus 1.4. In the second row, minus 1.6 times 0.92 plus 0 times minus 0.93 is minus 1.47. Add the two results. Minus 0.4 minus 1.4 is minus 1.8. Minus 0.4 minus 1.47 is minus 1.87. Squash them, and both become minus 0.95. Minus, minus is the pattern for glace. The output matrix gives la a logit of 0, glace 3.61, fond 0 and END minus 3.61. Softmax turns the 3.61 into a chance of 94.8 percent, so the decoder writes glace.

*On the board: the same full layout as the START step, with the new vector and the new old memory. A second board shows the output matrix rows worked out, the four logits and the four chances.*

## 14. The decoder reads glace

Now glace goes in. It is the third item, so its vector is 0, 0, 1, 0, and it picks out minus 0.4 and 0.4. The old memory is minus 0.95 and minus 0.95. In the first row, 0 times minus 0.95 plus 1.5 times minus 0.95 is minus 1.43. In the second row, minus 1.6 times minus 0.95 plus 0 times minus 0.95 is 1.52. Add the two results. Minus 0.4 minus 1.43 is minus 1.83. 0.4 plus 1.52 is 1.92. Squashing gives minus 0.95 and 0.96. Minus, plus is the pattern for fond. This time the logits are minus 3.82 for la, minus 0.02 for glace, 3.63 for fond and 0.02 for END. Fond gets a chance of 94.9 percent, so the decoder writes fond.

*On the board: the full step again with its own numbers, then the output matrix, the logits and the chances.*

## 15. The decoder reads fond

Fond is the fourth item, so its vector is 0, 0, 0, 1, and it picks out 0.4 and 0.4. The old memory is minus 0.95 and 0.96. In the first row, 0 times minus 0.95 plus 1.5 times 0.96 is 1.44. In the second row, minus 1.6 times minus 0.95 plus 0 times 0.96 is 1.52. Add the two results. 0.4 plus 1.44 is 1.84, and 0.4 plus 1.52 is 1.92. Squashing gives 0.95 and 0.96. Plus, plus is the pattern for END. The logits are minus 0.02 for la, minus 3.63 for glace, 0.02 for fond and 3.63 for END. END gets a chance of 94.9 percent, so the decoder stops. The French sentence is complete, la glace fond.

*On the board: the full step again with its own numbers, then the output matrix, the logits and the chances. At the end the finished sentence “la glace fond” is written with the END sign after it.*

## 16. Why the matrices are trained

The translation came out right because the weights were right, and nobody typed those in. A new network starts with random weights. Before training, ours gave la a chance of only 21 percent. Blind guessing between four items would give 25. After training it gave la 95 percent. Training starts with an example whose answer is known. The network makes its prediction, and the chance it gave to each correct word is checked. A low chance counts as a big mistake. From that mistake, the network works out whether each weight should go up or down. This feedback is called the gradient. Then the weights in all five matrices move a little, and the next round begins. Ours took about four thousand rounds. During training, the decoder is always given the correct previous word, even when its own guess was wrong. Otherwise one early mistake would spoil every step after it. This is called teacher forcing. Our network has seen only one sentence, so it has memorised it and cannot translate anything else. A real translator learns from millions of sentence pairs, so its weights have to work for many sentences.

*On the board: a matrix full of question marks, then bars for the chance of the correct word before and after training. Then a loop is drawn step by step, predict, compare, gradient, adjust, with arrows on the weights. A wrong guess is crossed out and the correct word is handed in for teacher forcing. Last, one sentence card beside a tall stack of cards.*

## 17. How many decoder blocks

We drew the decoder four times, so it is fair to ask whether the network has four decoder blocks. It has only one. That one block ran four times with the same weights, and only the input word and the memory changed. The number of steps is not fixed in advance, because the decoder keeps going until it chooses END. A longer sentence needs more steps, but the network still has 28 weights. Some networks do stack several RNNs on top of each other. Each of these is called a layer, and each layer has its own weights. The translator with 384 million weights had four layers in its encoder and four in its decoder. A bigger network has more numbers in its matrices. The arithmetic is still the multiplying and adding that turned ice melts into la glace fond.

*On the board: the four decoder boxes from before fold into one box with a loop and the number 28. A longer sentence runs through the same box for more steps. Then four encoder layers and four decoder layers are stacked, each with its own small matrix.*
