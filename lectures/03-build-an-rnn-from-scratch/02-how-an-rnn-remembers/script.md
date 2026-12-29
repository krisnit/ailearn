# How an RNN remembers: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. What we are going to build

Hello. In this video, we will see how a network remembers what it has read. We will build a small one, and follow it as it reads a sentence of two words, ice melts.

*On the board: The title. Then a small network, with “ice” and “melts” going into it one after the other.*

## 2. Reading needs a memory

Read this sentence with me. Ice melts. Now, what is melting? You said ice. But the last word you read was melts. So how did you know? You knew because ice was still in your head. This is how we read. We take one word at a time, and we carry the earlier words with us. We want a computer to read the same way. For that, we will use a neural network. A neural network is a program that learns from examples. Say you want it to tell cats from dogs. You don't write any rules for it. You show it thousands of photos, and you tell it which ones are cats and which ones are dogs. Slowly, it learns to tell them apart. But an ordinary neural network has no memory. Show it a photo, and it says cat. Show it the next photo, and it says dog. By then, it knows nothing about the first photo. For photos, that is fine. The second photo has nothing to do with the first one. But in a sentence, a word depends on the words before it. So people built a network that has a memory. It is called a recurrent neural network, or RNN for short. Recurrent means happening again and again. The network does the same work for every word, again and again. Let's build one, and make it read ice melts.

*On the board: “ice melts”, the question “what is melting?”, and an arc from “melts” back to “ice”. Then a plain network box. A cat photo goes in and “cat” comes out, then the box is wiped, then a dog photo goes in and “dog” comes out. Then a second box with a loop on it, labelled RNN.*

## 3. Turning a word into numbers

Let's start with the word ice. A computer can't do anything with a word. It can only work with numbers. So our first job is to turn ice into numbers. How does a real network do it? It has a long list of all the words it knows. There can be many thousands of words in it, and every word has its own place. Now suppose we want to show it the word ice. We go down the list until we find ice, and there we write a 1. In every other place, we write a 0. So we get a long column of zeros, with a single 1 in it. A list of numbers like this is called a vector. And because only one number in it is a 1, it is called a one-hot vector. In the real world, a network knows a huge number of words. But we want to understand how the network works inside, and for that we don't need all of them. So to keep it simple, let's say our network knows only two words, ice and melts. That means our column has only two places. The first place is for ice, and the second place is for melts. For ice, we write a 1 in the first place and a 0 in the second. So ice is 1, 0. For melts, it is the other way round. The first place gets a 0, and the second place gets a 1. So melts is 0, 1.

*On the board: The long list of words is drawn one word at a time. A finger moves down to “ice”, the 1 is written, then the zeros. Then our short column with two places, filled in for ice and then for melts.*

## 4. What the word itself is like

Look at 1, 0 again. What does it tell us about ice? Only that it is the first word in our list. It is like a roll number in a class. Roll number 1 tells you which student it is. But is that student tall? Is that student good at maths? The roll number can't tell you. It is the same here. 1, 0 doesn't tell the network that ice is cold, or that ice can melt. So we give every word a few more numbers. These numbers can say something about the word itself. In our network, every word gets two of them. Ice gets 0.3 and 0.2. Melts gets 0.6 and 0.6. In a minute, we will see where they come from. First, let's put them together. Here is the column for ice. Here is the column for melts. Put them side by side, and we get a small table. A table of numbers like this is called a matrix. Let's read it once. The first column belongs to ice, so it holds 0.3 and 0.2. The second column belongs to melts, so it holds 0.6 and 0.6. Every word comes into the network through this matrix, so we call it the input matrix.

*On the board: The column 1, 0 beside a student’s card with only a roll number, and “tall?” and “maths?” left blank. Then the two columns, which slide together into one matrix. Each column is ringed as it is read.*

## 5. Where the numbers come from

So who chose 0.3 and 0.2 for ice? Nobody did. The network found them by itself. Let's see how. In the beginning, the network knows nothing, so all its numbers are random. Now we give it a sentence to translate into French, say ice melts. With random numbers, the answer comes out as nonsense. So we show it the right answer. The network checks how wrong it was, and changes its numbers a little. Then it tries again. The answer is still wrong, but a little less wrong. So it changes the numbers a little more. It does this thousands of times, until the answers come out right. This is called training. And the numbers it found are called weights. So what does 0.3 mean? Does it mean cold? We can't say that, because nobody gave it a meaning. We only know that with these numbers, the network got the right answers.

*On the board: A matrix of random numbers, a nonsense translation with a cross, and the right answer beside it. The numbers change and it tries again, then “thousands of times”, then the final matrix with a tick.*

## 6. The network reads ice

Now let's give ice to the network. We multiply the input matrix by 1, 0. We go one row at a time. In each row, the first number is multiplied by the 1, and the second number is multiplied by the 0. Then we add the two results. In the top row, 0.3 times 1 plus 0.6 times 0 gives us 0.3. The bottom row works the same way and gives 0.2. Have you seen these two numbers before? They are the column for ice. The 1 kept that column, and the 0 wiped out the other one. So all we did was pick the column for ice out of the table. In books, the numbers that we get for a word are called its embedding. Our embedding has two numbers. In a real network, it can have hundreds.

*On the board: The input matrix times 1, 0, one row at a time. Arrows go from each number in the row to the number it is multiplied by. Every sum is written out. Then the column for ice is ringed, and the answer is labelled “embedding of ice”.*

## 7. The network forgets

The next word is melts, and melts is 0, 1. We do the same thing again. This time we get 0.6, 0.6, the column for melts. Now stop here, and ask the network a simple question. What is melting? It can't tell you. All it has is 0.6, 0.6, and that is only melts. It could be ice, or butter, or snow. The first word is gone.

*On the board: the input matrix times 0, 1, with arrows between the numbers and every sum written out. Then the question “What is melting?” beside 0.6, 0.6, with ice, butter and snow and a question mark. The word ice is crossed out.*

## 8. Giving the network a memory

You don't read like that. When you reach melts, you are still holding ice. So let's give the network something to hold too. We will give it two numbers, and it will change them after every word. These two numbers are its memory. In books, you will see another name for it, the hidden state. Why hidden? Because it stays inside the network. The person using the network never sees it. Now let's follow this memory through our sentence. Before the first word, the network has read nothing. There is nothing to remember, so the memory is 0, 0. We call it h0. The h is for hidden, and the 0 means that no word has been read yet. Then ice comes in. One word has been read, so now the memory is called h1. Then melts comes in. Two words have been read, so now the memory is called h2. Let's go back to ice for a moment. Before ice, the memory was h0. We will call that the old memory. After ice, the memory is h1. We will call that the new memory. Now move on to melts. This time, h1 is the old memory, and h2 is the new one. So the new memory of one word becomes the old memory of the next word.

*On the board: The network box holding two numbers. Then the chain h0, h1, h2, drawn one box at a time. “Old” and “new” are written under h0 and h1, then moved along to h1 and h2.*

## 9. The memory after ice

Let's fill in h1. The network has two things in front of it. One is the word, and we know that ice gives 0.3, 0.2. The other is the old memory, and that is 0, 0. How do we put them together? We add them. The old memory is still empty, so h1 is just 0.3, 0.2. Right now the memory holds ice and nothing else, because ice is all the network has read.

*On the board: the old memory 0, 0 plus the word 0.3, 0.2, with both sums written out. The answer goes into the box h1.*

## 10. How much should it keep?

Now melts comes in. It gives 0.6, 0.6. And the network still holds the old memory, 0.3, 0.2. Should we just add them, as we did before? With two words, that would work. But think of a sentence with fifty words. If we keep adding every word in full, the pile gets bigger and bigger. Soon, the newest word is buried under all the old ones. So before the network adds a new word, it cuts the old memory down. How much should it keep? The simplest way is to keep the same share of both numbers, say one fifth. But then the new top number would come only from the old top. The new bottom number would come only from the old bottom. What the network has read is spread over both numbers, so each new number should look at both. So for the new top number, we need two shares. One says how much of the old top to take, and the other says how much of the old bottom. The new bottom number needs two shares of its own. That makes four numbers. Put them in a table, with one row for the new top and one row for the new bottom. That table is a matrix, and because it works on the memory, we call it the memory matrix. In our network, the top row is 0.2 and 0.1. So at the top, we keep 0.2 of the old top number and 0.1 of the old bottom number. The bottom row has the same two numbers. And why these values? Nobody chose them. They started as random numbers, and training changed them little by little, just like the numbers in the input matrix. They ended up small, so our network keeps only a little of what it read before.

*On the board: A pile of words that grows until the new word is buried. Then the old memory, 0.3 and 0.2, with one arrow from each number to the new top number, and then two more to the new bottom number. Each arrow gets its share written on it. The four shares then move into a table, which becomes the memory matrix, with “old top” and “old bottom” above its columns. Then random numbers changing into 0.2 and 0.1.*

## 11. The memory after melts

Let's work it out. The old memory is 0.3, 0.2. For the new top number, we take 0.2 of the 0.3 and 0.1 of the 0.2. That is 0.06 plus 0.02, so we keep 0.08. The bottom row has the same numbers, so it gives 0.08 too. Look at this small number, 0.08. It is all that is left of ice. Now add the new word to it. 0.08 plus 0.6 is 0.68, at the top and at the bottom. So h2 is 0.68, 0.68. Without a memory, we ended with 0.6, 0.6. Now we have 0.68, 0.68. That extra 0.08 came from ice. If the first word had been different, this number would be different too. This is how an RNN remembers.

*On the board: the memory matrix times 0.3, 0.2, with arrows between the numbers and every sum written out. The 0.08 is ringed and labelled “what is left of ice”. Then the addition of 0.6, 0.6, and the answer goes into the box h2. Below, 0.6 and 0.68 are compared.*

## 12. One line for every word

We have now done the same work for two words. Let's write it in one line, so that we can use it for any word. We need a letter for each thing. The memory is h. You know that one already. The word that comes in is x. For ice, x is the 1, 0 that we started with. The input matrix is U. And the memory matrix is W. Now, what is the new memory made of? First, there is the part we keep from the old memory. That is W times the old memory. Then there is the new word. That is U times the word. Add the two, and we have the new memory. Let's try it with our two words. The first word is ice, so we call it x1. And h1 is W times h0, plus U times x1. But wait. We didn't use W when we read ice. Did we make a mistake? No. The old memory was 0, 0, so there was nothing to keep. The second word is melts, so that is x2. And h2 is W times h1, plus U times x2. Now compare the two lines. The word changed, from x1 to x2. The old memory changed, from h0 to h1. But W is the same in both lines, and so is U. A sentence with fifty words would need fifty lines, and every line would use the same W and the same U. That is why the network is called recurrent.

*On the board: The four letters, each with its name and its actual values. W is the matrix with rows 0.2, 0.1 and 0.2, 0.1. U is the matrix with rows 0.3, 0.6 and 0.2, 0.6. For ice, x is the column 1, 0, and h is the memory column, 0, 0 before the first word. The line is built piece by piece: W and the old memory, then U and the word. Then the line for ice and the line for melts, each with its values written under the letters. For ice, W times 0, 0 plus U times 1, 0 gives h1 = 0.3, 0.2. For melts, W times 0.3, 0.2 plus U times 0, 1 is 0.08, 0.08 plus 0.6, 0.6, which gives h2 = 0.68, 0.68. W and U are ringed in both lines, because their values are the same.*

## 13. Why we need the bias

Think of a taxi fare. The taxi charges 20 rupees for every kilometre, but the meter already shows 50 before it moves. That 50 is a starting amount, and no price per kilometre can produce it. It has to be added separately. Our network has the same gap. W and U only multiply, so if the old memory and the word are both zero, the new memory is stuck at zero. So we add a starting amount here too, and we call it the bias. In books, it is the plus b at the end of the line. It is the same for every word, and the network learns it in training, just like W and U. Our small network works without one, so we will leave it out.

*On the board: One slide. On the left, a taxi and its meter showing 50 at 0 kilometres, and the line fare = 20 × km + 50, with the 50 ringed as the starting amount. On the right, new memory = W × old memory + U × word + b, with the b ringed in the same colour.*

## 14. When the memory gets too big

There is one problem left. The memory goes through the memory matrix at every word. In our network, the numbers in that matrix are small, so the old words fade. But these numbers come from training, and training can also give a bigger number, such as 1.5. What happens then? Let's try it. To keep it simple, take a memory with just one number, and say it already holds a 1. And let the words add nothing, so that we watch only the memory. Every word multiplies the memory by 1.5. So after the first word, it is 1.5. After the second word, it is 2.25. After the third word, it is 3.375. Every time, the memory gets bigger. After twenty words, it is more than 3,300. Now a new word comes in, and it adds 0.6. What is 0.6 next to 3,300? Almost nothing. It is like someone whispering to you at a loud concert. The word is there, but the network can't hear it.

*On the board: The multiplications, one under the other, and a bar that grows each time until it leaves the board. A tiny 0.6 beside it, and someone whispering beside a big loudspeaker.*

## 15. What comes next

So our network can remember now, but its memory can grow too big. We will learn how to fix that in the next video, with a small calculation called tanh.

*On the board: The memory bar that grew too big, going into a box marked tanh and coming out small. Then “Next video: tanh”.*
