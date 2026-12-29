# How an RNN remembers: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. Reading needs a memory

Read this sentence with me. Ice melts. It has only two words. When you came to melts, you already knew what was melting, because you still had ice in your head. That is how all of us read. We take one word at a time, and we carry the earlier words with us. Now we want a computer to read the same sentence. We will use a neural network, which is a program that learns from examples. Show it thousands of photos of cats and dogs, and it learns to tell them apart. But an ordinary neural network has no memory. It looks at one photo, gives its answer, and starts fresh with the next one. That is fine for photos, but it does not work for a sentence. So people built a network that does have a memory. It is called a recurrent neural network, or RNN. Recurrent means that something happens again and again, and here the same work is done for every word. Let's build one, and make it read ice melts.

*On the board: “ice melts”, with an arc from “melts” back to “ice”. Then a box with a cat and a dog photo going in and the answers coming out. The box is empty after each photo. Then a second box with a loop on it, labelled RNN.*

## 2. Turning a word into numbers

A computer can't do anything with the word ice. It can only work with numbers. So the first job is to turn each word into numbers. A real network has a list of all the words it knows, and that can be many thousands of words. Every word has its own place in the list. To show the network a word, we write a 1 in that word's place, and a 0 in all the other places. This is called a one-hot vector. A vector is just a list of numbers, and one-hot means that only one of them is a 1. We want to do every sum by hand, so our network will know only two words, ice and melts. The first place is for ice, and the second place is for melts. So ice is 1, 0. And melts is 0, 1. We write them standing up, as columns.

*On the board: a long column of words, with a 1 beside one word and 0 beside all the others. Then our two places, labelled ice and melts, and the two columns 1, 0 and 0, 1.*

## 3. What the word itself is like

Look at 1, 0 again. All it tells us is that this word is ice. It is like a roll number in a class. Roll number 1 tells you which student it is, but it doesn't tell you anything about that student. It is the same here. 1, 0 doesn't tell the network that ice is cold, or that ice can melt. So we give every word a few more numbers, and these can say something about the word itself. In our network, every word gets two of them. Ice gets 0.3 and 0.2. Melts gets 0.6 and 0.6. Now put the two columns side by side, and we have a small table. The first column is for ice, and the second column is for melts. A table of numbers like this is called a matrix. This one is the input matrix, because it is where a word comes in.

*On the board: the column 1, 0 beside a student’s card with only a roll number on it. Then “cold?” and “can melt?” with question marks. Then the column for ice, the column for melts, and the two pushed together into one matrix.*

## 4. Where the numbers come from

You may be asking who chose 0.3 and 0.2. Nobody did. The network found them by itself. In the beginning, all its numbers are random. Give it a sentence to translate, and it gets it wrong. After every mistake, it changes the numbers a little, so that the next try is a bit better. It does this thousands of times, until it gets it right. This is called training, and the numbers it finds are called weights. So we can't look at 0.3 and say that it means cold. We only know that these numbers worked.

*On the board: a matrix with random numbers and a wrong translation with a cross. The numbers are changed, step by step, until the translation gets a tick and the matrix holds 0.3, 0.6, 0.2, 0.6.*

## 5. The network reads ice

Now let's give ice to the network. We multiply the input matrix by 1, 0. The top row will give us the top number, and the bottom row will give us the bottom number. Take the top row, 0.3 and 0.6. 0.3 times 1 is 0.3. 0.6 times 0 is 0. Add them, and we get 0.3. Now the bottom row, 0.2 and 0.6. 0.2 times 1 is 0.2. 0.6 times 0 is 0. Add them, and we get 0.2. So the answer is 0.3, 0.2. We have seen these two numbers before. They are the column for ice. The 1 picked up that column, and the 0 wiped out the other one. So all we really did was pick the column for ice out of the table. The numbers we get for a word are called its embedding. Our embedding has two numbers, and in a real network it can have hundreds.

*On the board: the input matrix times 1, 0. Each row is worked out in full with partners in matching colours. Then the column for ice is ringed, and the answer is labelled “embedding of ice”.*

## 6. The network forgets

The next word is melts, and melts is 0, 1. Take the top row. 0.3 times 0 is 0. 0.6 times 1 is 0.6. Add them, and we get 0.6. Now the bottom row. 0.2 times 0 is 0. 0.6 times 1 is 0.6. Add them, and we get 0.6. So melts gives us 0.6, 0.6. Now stop here, and ask the network a simple question. What is melting? It can't tell you. All it has is 0.6, 0.6, and that is only melts. It could be ice, or butter, or snow. The first word is gone.

*On the board: the input matrix times 0, 1, worked out in full. Then the question “What is melting?” beside 0.6, 0.6, with ice, butter and snow and a question mark. The word ice is crossed out.*

## 7. Giving the network a memory

You don't read like that. When you reach the second word, you are still holding the first one. So let's give the network something to hold. It is just two numbers, and we call it the hidden state. It is the network's memory. It is called hidden because it stays inside the network, and the person using it never sees it. Before the first word, there is nothing to remember, so the memory is 0, 0. We call it h0. The h stands for hidden, and the 0 tells us that no word has been read yet. After ice, the memory is h1. After melts, it is h2. So every time a word comes in, there is an old memory and a new memory. Old is before the network reads the word. New is after it reads the word. Then the next word comes, and the new memory becomes the old one.

*On the board: a chain of three boxes, h0 with 0, 0 in it, then h1 with “ice” coming in, then h2 with “melts” coming in. “Old memory” and “new memory” are written under h0 and h1, and then under h1 and h2.*

## 8. The memory after ice

Let's fill in h1. The network has two things in front of it. One is the word, and we know that ice gives 0.3, 0.2. The other is the old memory, and that is 0, 0. How do we put them together? We add them. At the top, 0 plus 0.3 is 0.3. At the bottom, 0 plus 0.2 is 0.2. So h1 is 0.3, 0.2. Right now the memory holds ice and nothing else, because ice is all the network has read.

*On the board: the old memory 0, 0 plus the word 0.3, 0.2, with both sums written out. The answer goes into the box h1.*

## 9. How much should it keep?

Now melts comes in. It gives 0.6, 0.6, and the old memory is 0.3, 0.2. We could simply add them again. But think of a sentence with fifty words. If we keep adding every word in full, the newest word gets buried under all the old ones. So before adding, the network cuts the old memory down. It does that with a second matrix, called the memory matrix. Ours has 0.2 and 0.1 in the top row, and 0.2 and 0.1 in the bottom row. The first column is for the old top number, and the second column is for the old bottom number. Read the top row like this. To make the new top number, take 0.2 of the old top number, and 0.1 of the old bottom number. The bottom row makes the new bottom number in the same way. 0.2 is only a fifth, and 0.1 is only a tenth. So our network keeps just a little of what it read before. These numbers were found in training too.

*On the board: a tall stack of old words with a tiny new word under it. Then the memory matrix, with its columns labelled “old top” and “old bottom” and its rows labelled “new top” and “new bottom”. Two bars show a fifth and a tenth.*

## 10. The memory after melts

Let's work it out. The old memory is 0.3, 0.2. Take the top row of the memory matrix. 0.2 times 0.3 is 0.06. 0.1 times 0.2 is 0.02. Add them, and we get 0.08. The bottom row has the same numbers, so we do the same sum again. 0.2 times 0.3 is 0.06. 0.1 times 0.2 is 0.02. Add them, and we get 0.08. Look at this small number, 0.08. It is all that is left of ice. Now add the new word to it. At the top, 0.08 plus 0.6 is 0.68. At the bottom, 0.08 plus 0.6 is 0.68. So h2 is 0.68, 0.68. Without a memory, we ended with 0.6, 0.6. Now we have 0.68, 0.68. That extra 0.08 came from ice. If the first word had been different, this number would be different too. This is how an RNN remembers.

*On the board: the memory matrix times 0.3, 0.2, worked out in full. The 0.08 is ringed and labelled “what is left of ice”. Then the addition of 0.6, 0.6, and the answer goes into the box h2. Below, 0.6 and 0.68 are compared.*

## 11. One line for every word

Let's write what we did in one line, so that we can use it for any word. The memory is h. The word is x, so for ice, x is the 1, 0 we started with. The input matrix is U, and the memory matrix is W. So the new memory is W times the old memory, plus U times the word. For ice, h1 is W times h0 plus U times x1. We didn't use W when we read ice. That was fine, because the old memory was 0, 0, and anything times 0 is 0. For melts, h2 is W times h1 plus U times x2. Now look at the two lines together. The word changed, and the memory changed. But W and U stayed the same. The sentence can have two words or fifty, and the network uses the same two matrices again and again. That is the recurrent part.

*On the board: the names h, x, U and W are written beside the things they stand for. Then the general line, the line for ice and the line for melts, one under the other. W and U are ringed in both lines. Then one box with a loop and many words going in.*

## 12. The extra b

In most books, you will see one more letter in this line. It says plus b at the end. The b is called the bias. It is just two more numbers, and we add the same two every time. Suppose we have 0.68, 0.68, and the bias is 0.1, 0.1. At the top, 0.68 plus 0.1 is 0.78. At the bottom, 0.68 plus 0.1 is 0.78. That is all the bias does. It is learned in training, like the other numbers. We left it out of our network, so that there is less to add.

*On the board: the general line with “+ b” added at the end. Then 0.68, 0.68 plus 0.1, 0.1, with both sums written out.*

## 13. When the memory gets too big

One thing can still go wrong. The memory goes through the memory matrix at every word. The numbers in ours are small, so old words fade quickly. But training can also give a bigger number, such as 1.5. Let's see what happens then. Take a memory with just one number, 1, and let the words add nothing. After one word, 1.5 times 1 is 1.5. After two words, 1.5 times 1.5 is 2.25. After three words, 1.5 times 2.25 is 3.375. It keeps growing, and after twenty words the memory is more than 3,300. Now a new word comes in and adds 0.6. Who will notice 0.6 next to 3,300? The network can't hear the new word any more. So we need something that stops the memory from growing too big. In an RNN, tanh does that job.

*On the board: 1 going round the loop, with each multiplication written out. Bars grow at every step until the last one leaves the board. A tiny 0.6 stands beside it. Then a gate labelled tanh is drawn on the loop.*
