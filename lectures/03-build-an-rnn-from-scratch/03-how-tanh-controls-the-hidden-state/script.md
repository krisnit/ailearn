# How tanh controls the hidden state: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. How tanh controls the hidden state

Hello. In this video, we will see how an RNN stops its hidden state from growing too big. We will do it with a function called tanh, and then use it to read our sentence, ice melts.

*On the board: The title. Then a tall bar labelled “hidden state” going into a box marked tanh, and a short bar coming out.*

## 2. The hidden state that grew too big

Let's start from where the last video stopped. An RNN reads one word at a time, and it carries what it has read in a vector called the hidden state. At every time step, the previous hidden state is multiplied by the recurrent weight matrix, W. Then the embedding of the new word is added.

With W as 1.5, the hidden state went from 1 to more than 3,300 in just twenty time steps. After that, a new word that added only 0.6 was lost. So our test in this video is to keep the hidden state small enough that the same 0.6 clearly changes it.

*On the board: The step written once with labels, “previous hidden state × W + embedding of the new word = new hidden state”. Then the picture from the last video as a reminder, W = 1.5, with a bar for h0 = 1, h1 = 1.5, h2 = 2.25, h3 = 3.375 and h20 = 3,325, and a tiny 0.6 beside the last one. At the bottom, a box that stays for later, “Our test: a new word adds 0.6. Does the hidden state change?”*

## 3. Clipping the hidden state at 1

What is the simplest way to keep a number small? Set a limit, and cut off anything above it. This is called clipping. Our embeddings are numbers like 0.3 and 0.6, so let's put the limit at 1, which is not far from them.

Now run the same network again. The first time step gives 1.5, and clipping brings it down to 1. In the next time step, 1 times 1.5 is 1.5 again, and it is clipped to 1 again. So the hidden state stays at 1, and it can't grow any more.

But does it pass our test? The new word comes in and adds 0.6. Now we have 1.5 plus 0.6, which is 2.1. Clipping turns that into 1 as well. With the new word we get 1, and without it we also get 1. The hidden state is small now, but the new word is still lost.

It is like a kitchen scale that can't show more than 1 kilo. Put 1.5 kilos of rice on it, and it shows 1. Add 600 grams more, and it still shows 1.

*On the board: A line at 1 with everything above it cut off. Time step 1, 1.5 × 1 = 1.5, clipped to 1. Time step 2, the same. Then two columns side by side, “without the new word” 1.5 × 1 = 1.5, clipped to 1, and “with the new word” 1.5 × 1 + 0.6 = 2.1, clipped to 1. The two 1s are ringed, with “same” and a cross on the test box. Then a kitchen scale marked “max 1 kg”, with 1.5 kg of rice and the display at 1. Another 0.6 kg is poured on, and the display stays at 1.*

## 4. What the function has to do

Clipping failed because it gives every large number the same output. So let's write down what we want instead.

First, the output should never go past 1. Second, a bigger number should still give a bigger output, so that 2.1 and 1.5 don't come out the same. Third, a small number like 0.3 is not a problem, so it should come out almost unchanged.

There is one more thing. Weights can also be negative, so the numbers in a hidden state can be negative too. They can grow in that direction as well, so we need a limit at minus 1, and the sign should stay as it is.

*On the board: A box marked “function” with a question mark, a number going in and a number coming out. Beside it, the list is written as it is spoken, “stays between −1 and 1”, “bigger in, bigger out”, “small numbers almost unchanged”, “keeps the sign”. Under the second, 1.5 and 2.1 go in and two different outputs come out.*

## 5. A fraction that never reaches 1

How can an output keep growing and still never reach 1? Think of a fraction whose top is always a little smaller than its bottom. 8 out of 10 is less than 1. 98 out of 100 is closer to 1, but it is still less.

We can always make such a fraction from two positive numbers. On the top, we take the first number minus the second. At the bottom, we take the first number plus the second. If the two numbers are 9 and 1, the top is 8 and the bottom is 10, so we get 0.8. If they are 99 and 1, we get 98 out of 100, which is 0.98. The bigger the first number is compared to the second, the closer we get to 1. But we never reach it, because the top always loses something and the bottom always gains it.

Now swap them, so that the first number is 1 and the second is 9. The top becomes minus 8, and we get minus 0.8. So this fraction gives us the negative side as well, and it never reaches minus 1.

*On the board: The fraction (first − second) ÷ (first + second), with the first number in blue and the second in red. Then (9 − 1) ÷ (9 + 1) = 8 ÷ 10 = 0.8, (99 − 1) ÷ (99 + 1) = 98 ÷ 100 = 0.98, and (1 − 9) ÷ (1 + 9) = −8 ÷ 10 = −0.8. A number line from −1 to 1 gets a dot for each answer.*

## 6. Turning one number into two with powers

But our function gets only one number, and this fraction needs two. Let's call the number that goes in z. From z, we have to make two positive numbers. When z goes up, the first one should grow and the second one should shrink.

Powers do exactly this. Take 2 to the power z as the first number. When z is 1, 2 and 3, it gives 2, 4 and 8. For the second number, take 2 to the power minus z. A minus in the power means 1 divided by that power, so we get a half, a quarter and one eighth. The first one grows and the second one shrinks. And however small the second one gets, it never becomes zero or negative.

What if z itself is negative? Then the two powers change places, just like the 9 and the 1 did. So the output becomes negative, and the sign is kept.

*On the board: z goes in, and two arrows come out, 2ᶻ in blue and 2⁻ᶻ in red. A small table with rows z, 2ᶻ and 2⁻ᶻ, filled in for 1, 2 and 3. Under it, 2⁻³ = 1 ÷ 2³ = 1 ÷ 8 = 0.125. Blue bars grow and red bars shrink. Then z = −3 is added, with 0.125 and 8 swapped.*

## 7. Why tanh uses e

We used 2 here, but why 2? With any number above 1, the output stays between minus 1 and 1. But our list had one more wish, that a small number should come out almost unchanged. So let's put in 0.3 and see what we get.

With powers of 2, 0.3 comes out as about 0.2, so it shrinks. With powers of 10, it comes out as about 0.6, so it doubles. So 2 makes small numbers smaller, and 10 makes them bigger. Somewhere in between, there is one number that does neither. It is about 2.718, and it is called e. With e, 0.3 comes out as 0.29, and 0.1 comes out as 0.0997. The closer the input is to zero, the less it changes.

e is a fixed number, just like pi. You may have met it in maths, where it appears whenever something grows continuously.

So now our function is complete. On the top, we have e to the power z minus e to the power minus z. At the bottom, we add the same two powers. This function is called tanh, which is short for hyperbolic tangent.

*On the board: The fraction worked out for z = 0.3 in three rows. For 2, (1.231 − 0.812) ÷ (1.231 + 0.812) = 0.419 ÷ 2.043 = 0.21. For 10, (1.995 − 0.501) ÷ (1.995 + 0.501) = 1.494 ÷ 2.496 = 0.60. For e, (1.350 − 0.741) ÷ (1.350 + 0.741) = 0.609 ÷ 2.091 = 0.29. Then z = 0.1 with e, (1.1052 − 0.9048) ÷ (1.1052 + 0.9048) = 0.2003 ÷ 2.0100 = 0.0997. Three bars beside a dotted line at 0.3. Then e ≈ 2.718 beside π ≈ 3.142. Then the formula tanh(z) = (eᶻ − e⁻ᶻ) ÷ (eᶻ + e⁻ᶻ), in the same blue and red.*

## 8. Calculating tanh

Let's use it on the first number that worried us. In the first time step, 1 times 1.5 gave us 1.5. So z is 1.5.

First, we need the two powers. e to the power 1.5 is about 4.482. e to the power minus 1.5 is 1 divided by that, which is about 0.223. On the top, 4.482 minus 0.223 is 4.259. At the bottom, 4.482 plus 0.223 is 4.705. Now divide the top by the bottom, and we get about 0.91. So 1.5 went in, and 0.91 came out.

What about a much bigger number, such as 5? Now the first power is about 148, and the second is only about 0.007. Taking away 0.007 or adding it hardly matters, so the top and the bottom are almost equal. The output is 0.9999, just under 1.

*On the board: A table with a row for each step, “eᶻ”, “e⁻ᶻ”, “top: eᶻ − e⁻ᶻ”, “bottom: eᶻ + e⁻ᶻ” and “tanh(z) = top ÷ bottom”. The column for z = 1.5 is filled in as it is spoken, 4.482, 1 ÷ 4.482 = 0.223, 4.482 − 0.223 = 4.259, 4.482 + 0.223 = 4.705, 4.259 ÷ 4.705 = 0.91. Then the column for z = 5, 148.413, 1 ÷ 148.413 = 0.007, 148.406, 148.420, 0.9999.*

## 9. The tanh curve

If we do this for many values of z and join the points, we get the tanh curve. The value of z is along the bottom, and tanh of z is up the side.

Look at the middle first. Zero gives zero, and near zero the curve is almost a straight line. That is why 0.3 came out as 0.29. As z gets bigger, the curve bends, and then it runs just below 1. On the left side it is the same shape turned upside down, and it runs just above minus 1.

Now find 1.5 and 2.1 on the curve. These are the two numbers that clipping could not tell apart. Here, 1.5 gives 0.91 and 2.1 gives 0.97, so they are still different.

But do you see how flat the curve is on the far right? 5 and 6 both come out as almost 1. So tanh can tell large numbers apart only when they are not too large. Let's see if our network stays in the good part of the curve.

*On the board: The two axes, “z (input)” and “tanh(z) (output)”, with dotted lines at 1 and −1. The points for 0, 0.3, 1.5 and 5 are placed, and the curve is drawn through them, then the left half. Then 1.5 and 2.1 are marked in colour, with their outputs 0.91 and 0.97. Beside it, a small drawing of clipping, where both give 1. Then the flat part is shaded, with 5 → 0.99991 and 6 → 0.99999.*

## 10. Putting tanh into the RNN

Where does tanh go in the RNN? In the last video, we wrote the hidden state formula. The first part is W times the previous hidden state. The second part is U times the input, which gives the embedding of the new word. The last part is the bias, b.

The new hidden state is what can get too big, so we put tanh around this whole sum. First we multiply and add as before. Then every number in the result goes through tanh, one by one. What comes out is the new hidden state, and that is what the next time step gets. A function used like this inside a neural network is called an activation function.

*On the board: hₜ = W hₜ₋₁ + U xₜ + b, with each letter labelled, “recurrent weight matrix”, “previous hidden state”, “input weight matrix”, “input” and “bias”. Then the brackets and the word tanh are added, hₜ = tanh(W hₜ₋₁ + U xₜ + b). Below it, a column of two numbers, z1 and z2, each going through its own tanh box into the new hidden state. Then the label “activation function”.*

## 11. Testing the hidden state again

Now let's run the network that went past 3,300. W is still 1.5, and h0 is still 1. We have already done the first time step, where tanh turned 1.5 into 0.91. So h1 is 0.91.

In the second time step, 0.91 times 1.5 is about 1.36, and tanh brings it down to 0.88. In the third, we get 0.87. After a few more time steps it settles at about 0.86 and stays there. Why does it stop growing? After the first time step, the hidden state is always below 1, so W times it is always below 1.5. It has no way to build up. And 1.5 is still far from the flat part of the curve, so tanh can still tell our numbers apart.

Now comes our test. If no word comes in, the hidden state stays at 0.86. If the new word adds 0.6, we have 1.5 times 0.86, plus 0.6, which is 1.89. tanh turns that into 0.96. So the hidden state moves from 0.86 to 0.96, and the network can see that a new word came in.

Without tanh, the same word changed the hidden state by about 0.01 percent. Now it changes it by more than ten percent.

*On the board: Each time step in full, h1 = tanh(1.5 × 1) = tanh(1.5) = 0.905, h2 = tanh(1.5 × 0.905) = tanh(1.358) = 0.876, h3 = tanh(1.5 × 0.876) = tanh(1.314) = 0.865, up to h20 = 0.86. Two lines on one graph, “without tanh” leaving the board and “with tanh” going flat at 0.86. Then the test box comes back, with “without the new word” tanh(1.5 × 0.86) = tanh(1.29) = 0.86, and “with the new word” tanh(1.5 × 0.86 + 0.6) = tanh(1.89) = 0.96. A tick on the test box. Then “without tanh” 1.5 × 3,325 = 4,988, 4,988 + 0.6 = 4,988.6 and 0.6 ÷ 4,988 = 0.01% beside “with tanh” 0.955 − 0.859 = 0.096 and 0.096 ÷ 0.859 = 11%.*

## 12. Reading ice melts with tanh

So tanh stops the hidden state from growing. But it also changes every number in it, so does our network still remember ice? In the last video, we asked it one question, what is melting? To answer, h2 has to carry something of ice. So let's read ice melts again, this time with tanh.

In the first time step, the sum is the embedding of ice, 0.3 and 0.2. These are small, so tanh hardly changes them, and h1 is 0.29, 0.20.

In the second time step, the recurrent weight matrix takes 0.2 of the 0.29 and 0.1 of the 0.20, which is about 0.08. Both rows have the same weights, so we get 0.08 in both places. We add the embedding of melts, which is 0.6 in both places, and the sum is 0.68. tanh turns it into 0.59, so h2 is 0.59, 0.59.

Is ice still in there? Let's check what h2 would be without it. Then the sum would be only 0.6, and tanh would give 0.54. With ice, it is 0.59. So h2 still carries something of ice, and now no number in it can ever go past 1.

*On the board: The strip h0, h1, h2 at the top. Time step 1, W × h0 + U × x1 with all the values, 0 + 0.3 = 0.3 and 0 + 0.2 = 0.2, then “tanh” and h1 = 0.29, 0.20. Time step 2, W × h1 with arrows for the current row, 0.2 × 0.29 + 0.1 × 0.20 = 0.058 + 0.020 = 0.078 ≈ 0.08 for both rows, then the embedding of melts, 0.08 + 0.6 = 0.68 in both places, then tanh(0.68) = 0.59 and h2. The tanh sums stay in a side column, (1.350 − 0.741) ÷ (1.350 + 0.741) = 0.29, (1.221 − 0.819) ÷ (1.221 + 0.819) = 0.20, (1.974 − 0.507) ÷ (1.974 + 0.507) = 0.59. Then “without ice” tanh(0.6) = 0.54 beside “with ice” tanh(0.68) = 0.59, and the small difference is ringed and joined to ice.*

## 13. What comes next

So our RNN can read a whole sentence now, and its hidden state stays small. But how do we turn that hidden state into a French sentence? We will learn that in the next video, with an encoder and a decoder.

*On the board: h2 with an arrow to three empty places for French words, and a question mark. Then “Next video: encoder and decoder”.*
