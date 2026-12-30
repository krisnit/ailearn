# How an RNN remembers: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. How an RNN remembers

Hello. In this video, we will see how a network remembers what it has read. We will build a small one, and follow it as it reads a sentence of two words, ice melts.

*On the board: The title. Then a small network, with “ice” and “melts” going into it one after the other.*

## 2. Why a network needs a memory

Read this sentence with me. Ice melts. Now, what is melting? You said ice. But the last word you read was melts. So how did you know? You knew because ice was still in your head. This is how we read. We take one word at a time, and we carry the earlier words with us. Keep this question in mind, because we will ask our network the same thing.

What kind of network can answer it? Let's first look at an ordinary neural network. A neural network is a program that learns from examples. Say you want it to tell cats from dogs. You don't write any rules for it. You show it thousands of photos, and you tell it which ones are cats and which ones are dogs. Slowly, it learns to tell them apart. Now show it two photos, one after the other. For the first one, it says cat. For the next one, it says dog. By then, it knows nothing about the first photo.

For photos, that is fine, because the second photo has nothing to do with the first one. But it doesn't work for our question. To know what is melting, the network has to remember ice when it reaches melts. So people built a network that has a memory. It is called a recurrent neural network, or RNN for short. Recurrent means happening again and again. We will see where that name comes from once we have built one.

*On the board: “ice melts”, the question “what is melting?”, and an arc from “melts” back to “ice”. The question goes into a small box that comes back later. Then an ordinary network, a cat photo and a dog photo one after the other, with the cat forgotten. Then the network with a loop on it, labelled RNN.*

## 3. Turning words into one-hot vectors

To read ice melts, our network has to start with the first word, ice. But a computer can't do anything with a word. It can only work with numbers. So before anything else, we have to turn ice into numbers.

How does a real network do it? It has a long list of all the words it knows, and every word has its own place in the list. To show it the word ice, we go down the list until we find ice, and there we write a 1. In every other place, we write a 0. So we get a long column of zeros, with a single 1 in it. A list of numbers like this is called a vector. And because only one number in it is a 1, it is called a one-hot vector.

In the real world, that list has a huge number of words. But we want to understand how the network works inside, and for that we don't need all of them. So to keep it simple, let's say our network knows only two words, ice and melts. Now our column has only two places, the first for ice and the second for melts. So ice is 1, 0, and melts is the other way round, 0, 1.

*On the board: The long list of words is drawn one word at a time. A finger moves down to “ice”, the 1 is written, then the zeros. Then our short column with two places, filled in for ice and then for melts.*

## 4. The input matrix

So the network can now tell which word it is reading. But does it know anything about that word? Think of a roll number in a class. Roll number 1 tells you which student it is. But is that student tall? Is that student good at maths? The roll number can't tell you. Our 1, 0 is just like that roll number. It doesn't tell the network that ice is cold, or that ice can melt.

So we give every word a few more numbers, and these can say something about the word itself. In our network, every word gets two of them. Ice gets 0.3 and 0.2. Melts gets 0.6 and 0.6. Let's put the two columns side by side, ice first and then melts. Now we have a small table, and a table of numbers like this is called a matrix. Every word will come into the network through this matrix, so we call it the input matrix.

*On the board: The column 1, 0 beside a student’s card with only a roll number, and “tall?” and “maths?” left blank. Then the two columns, which slide together into one matrix. Each column is ringed as it is read.*

## 5. How the network learns its weights

But who decided that ice should get 0.3 and 0.2? Nobody did. The network found these numbers by itself. In the beginning, it knows nothing, so all its numbers are random. Now we give it a sentence to translate into French, say our own ice melts. With random numbers, the answer comes out as nonsense. So we show it the right answer. The network checks how wrong it was, and changes its numbers a little. Then it tries again, and this time it is a little less wrong. It does this thousands of times, until the answers come out right. This is called training, and the numbers it found are called weights. So our input matrix is a weight matrix, and from now on we will call it the input weight matrix.

So does 0.3 mean cold? We can't say that, because nobody gave it a meaning. We only know that with these numbers, the network got the right answers.

*On the board: A matrix of random numbers, a nonsense translation with a cross, and the right answer beside it. The numbers change and it tries again, then “thousands of times”, then the final matrix with a tick. Under it, “input weight matrix”.*

## 6. Getting the embedding of ice

Now we have what we need to read the first word. We have its one-hot vector, 1, 0, and we have the input weight matrix, which holds the weights for both words. To get the weights for ice, we multiply the matrix by the vector.

We go one row at a time. In each row, the first number is multiplied by the 1, and the second number is multiplied by the 0. Then we add the two results. In the top row, 0.3 times 1 plus 0.6 times 0 gives us 0.3. The bottom row works the same way and gives 0.2. These are exactly the two weights for ice. So the one-hot vector simply picks the right column out of the matrix. The vector that we get for a word is called its embedding, so this is the embedding of ice. Ours has two numbers, and in a real network it can have hundreds.

*On the board: The input weight matrix times 1, 0, one row at a time. Arrows go from each number in the row to the number it is multiplied by. Every sum is written out. Then the column for ice is ringed, and the answer is labelled “embedding of ice”.*

## 7. The network forgets ice

Then comes melts. Its one-hot vector is 0, 1, so this time the multiplication picks the second column, and we get the embedding of melts. With that, our network has read the whole sentence.

Now remember why we are building it. When you read ice melts, you knew that ice was melting, because ice was still in your head. We want our network to know that too. So let's test it with the same question. What is melting?

To answer, it needs something from the word ice. But all it has now is the embedding of melts. So what melted could be ice, or butter, or snow. The network can't tell. The embedding of ice is gone, just as the first photo was gone when the second one came.

*On the board: The input weight matrix times 0, 1, with arrows between the numbers and every sum written out. The answer is labelled “embedding of melts”. Then the slide “Does it remember ice?”. The sentence “ice melts” is written with the arc from the start, from “melts” back to “ice”, and “you knew: ice”. Below it, our network is asked “what is melting?”, beside the column 0.6, 0.6, labelled “embedding of melts”. Ice, butter and snow each get a question mark, and the embedding of ice is crossed out.*

## 8. The hidden state

You could answer that question, because you were still holding ice when you reached melts. So our network needs a memory too. We give it a vector of two numbers that it keeps with it and updates after every word. This vector is called the hidden state. It is hidden because it stays inside the network, and we never see it in the output.

We write the hidden state as h. Before the first word, the network has read nothing, so we start with h0, which is all zeros. After ice, the hidden state becomes h1, and after melts, it becomes h2. Reading one word is called one time step, so our sentence takes two time steps.

At each time step, the network combines two things, the previous hidden state and the embedding of the new word. The simplest way to combine them is to add them. In the first time step, h0 is all zeros, so h1 is just the embedding of ice. The hidden state now carries ice into the next time step.

*On the board: The network box holding two numbers, first labelled “memory”, then “hidden state”. Then the chain h0, h1, h2, with “time step 1: ice” and “time step 2: melts” on the arrows. Then one line, h0 plus the embedding of ice gives h1, as columns with both sums written out. Every column has its label, “h0”, “embedding of ice” and “h1”.*

## 9. The recurrent weight matrix

In the second time step, the previous hidden state is h1, and the new word is melts. Should we simply add them again? Here, that works. The first number in h1 is 0.3, and melts adds 0.6 to it, so the new word clearly changes the hidden state. But now think of a sentence of fifty words. Every word brings a small number like these, say 0.5, and it is added to the same total. After 49 words, that total is already 24.5. The last word also brings only 0.5, so the total moves from 24.5 to 25. That is a change of about two percent, so the network can hardly tell that a new word came in.

The new word didn't get any smaller. The total it is added to became too big. So before we add a new embedding, we scale down the previous hidden state. We could multiply both of its numbers by the same small value. But then each number in the new hidden state would depend on only one number from the previous one. What the network has read is spread over both, so each new number should use both.

That means two weights for the first number and two for the second, which gives us a two by two matrix. The network uses it again at every time step, so it is called the recurrent weight matrix. Its weights are learned in training, just like the input weight matrix. In our network, both rows came out as 0.2 and 0.1. These are small weights, so only a little of the previous hidden state is kept.

*On the board: First h1 plus the embedding of melts, with 0.3 growing to 0.9. Then a sentence of 50 words. A running total is written as the words come in, 0.5, 1.0, 1.5 and so on up to 24.5, beside a bar that grows with it. The last word adds a thin slice, 24.5 + 0.5 = 25, labelled “only 2% more”. Then h1 on the left and the new hidden state on the right, with two arrows into each new number. The four weights on the arrows move into a two by two matrix, labelled “recurrent weight matrix”. Random numbers change into 0.2 and 0.1.*

## 10. Calculating the hidden state after melts

Now we can calculate h2. It is made from two things, h1, which carries ice, and the embedding of melts. First, we multiply the recurrent weight matrix by h1, one row at a time. The first row gives 0.2 times 0.3 plus 0.1 times 0.2, which is 0.08. The second row has the same weights, so it gives 0.08 as well. This is h1 after scaling it down, so it is the part of ice that we keep.

To this, we add the embedding of melts, and the new hidden state, h2, is 0.68, 0.68.

Now let's go back to our question. What is melting? Without a hidden state, the network had only the embedding of melts, and ice was gone. Now h2 has an extra 0.08, and that came from ice. If the first word had been different, h2 would be different too. So the hidden state after melts still carries something of ice, and this is how an RNN remembers.

*On the board: The chain h0, h1, h2 stays in a small strip at the top, with h1 and h2 ringed for this time step. The recurrent weight matrix times h1, with arrows for the current row and every sum written out, giving 0.08, 0.08, labelled “recurrent weight matrix × h1 (kept from ice)”. This column stays on the board. Then plus the column 0.6, 0.6, labelled “embedding of melts”, gives 0.68, 0.68, labelled “h2, the new hidden state”, with both sums written out. Then the box “what is melting?” comes back, with the embedding of melts beside h2, and an arrow from the extra 0.08 to ice.*

## 11. The hidden state formula

We calculated the hidden state in the same way at both time steps, so we can write that calculation as a formula. It will work for a sentence of any length. The input at a time step is x, which is the one-hot vector of the word. The input weight matrix is U, and the recurrent weight matrix is W.

If the current time step is t, then the previous one is t minus 1. So the hidden state at t is W times the hidden state at t minus 1, plus U times the input at t. The first part is what we keep from the previous hidden state. The second part is the embedding of the new word.

Now look at what changes from one time step to the next. The input changes, and the hidden state changes, but W and U stay the same. A sentence of fifty words uses the same W and the same U fifty times. This is called weight sharing. And because the same step happens again and again, the network is called recurrent.

*On the board: The formula hₜ = W hₜ₋₁ + U xₜ, built piece by piece. Under each letter are its name and its actual values for the second time step, so W has rows 0.2, 0.1 and 0.2, 0.1, h1 is 0.3, 0.2, U has rows 0.3, 0.6 and 0.2, 0.6, and x2 is 0, 1. Then the two time steps one under the other, each with its values and its full calculation, and W and U ringed and labelled “weight sharing”.*

## 12. The bias

One thing is still missing from this formula. W multiplies the hidden state, and U multiplies the input. So if both of those are zero, the new hidden state is always zero, whatever weights the network learns.

A taxi fare shows us how to fix it. The taxi charges 20 rupees for every kilometre, but the meter already shows 50 before it moves. No price per kilometre can produce that 50, so it is added separately, as a starting amount. In our formula, this starting amount is called the bias, and we write it as plus b. It is also learned in training, and it is the same at every time step. Our small network works without one, so we will leave it out.

*On the board: One slide. On the left, a taxi with its meter showing 50 at 0 kilometres, and fare = 20 × km + 50, with the 50 ringed. On the right, hₜ = W hₜ₋₁ + U xₜ + b, with the b ringed in the same colour.*

## 13. When the hidden state gets too big

Now let's look at W once more. We brought it in to stop the hidden state from growing, and in our network it does that, because its weights are small. But the weights come from training. What if training gives us a bigger weight, such as 1.5?

To see what happens, let's take the smallest case, a hidden state with just one number. Then W is also just one number, and here it is 1.5. Let's say h0 is 1 this time, and leave the inputs out, so that we watch only W. At every time step, the previous hidden state is multiplied by W. So h1 is 1.5, h2 is 2.25, and by h20 it is more than 3,300.

So the problem we saw with fifty words is back, and it is much worse. If the next word adds only 0.6 to a hidden state of 3,300, it makes almost no difference. It is like someone whispering to you at a loud concert. The word is there, but the network can hardly notice it.

*On the board: W with its small weights and a small hidden state. Then “W = 1.5 (recurrent weight)” and “h0 = 1 (hidden state)”, in two colours. The steps are written one under the other, h1 = W × h0 = 1.5 × 1 = 1.5, h2 = W × h1 = 1.5 × 1.5 = 2.25, h3 = W × h2 = 1.5 × 2.25 = 3.375, and so on to h20, more than 3,300. Beside them, a bar for each hidden state, labelled h0, h1, h2, h3 and h20, and the last one goes past the edge of the board. A tiny 0.6 beside it, labelled “embedding of the next word”, and someone whispering beside a big loudspeaker.*

## 14. What comes next

So our network can remember now, but its hidden state can grow too big. We will learn how to fix that in the next video, with a function called tanh.

*On the board: The hidden state that grew too big, going into a box marked tanh and coming out small. Then “Next video: tanh”.*
