# How softmax turns logits into probabilities: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. How softmax turns logits into probabilities

Hello. In this video, we will see how a network tells us how sure it is about a word. We will do it with a function called softmax, on the logits from our last video.

*On the board: The title. Then four logits going into a box marked softmax, and four percentages coming out.*

## 2. How sure is the network?

Our decoder was translating ice melts into French. At its first time step, it gave a logit to each of its four choices, and la had the highest one, 3.70. So it wrote la. But how sure was it?

3.70 alone can't tell us. Suppose glace had 3.60. La would still win, but only just, and the network would be almost as happy to write glace. In our network glace has only 0.02, so la is far ahead. So we have to look at all four logits together.

What we want is a percentage for each choice. If la gets 95 percent, anyone can see that the network is sure. And the four percentages should add up to 100, because the decoder writes exactly one of these four. A percentage like this is called a probability.

*On the board: The four logits from the last video, la 3.70, glace 0.02, fond −3.52 and END −0.02, with “how sure?” beside la. Then two small rows of bars, “la 3.70, glace 3.60, a close race” and “la 3.70, glace 0.02, far ahead”. Then four boxes with a % sign, joined by a bracket marked “adds up to 100%”, and the label “probabilities”.*

## 3. Dividing by the total

How do we usually turn numbers into percentages? Think of an election. We divide the votes of each candidate by the total votes. So let's do the same with our logits.

The total of the four logits is 0.18. Divide 3.70 by that, and la gets more than 2,000 percent. And fond gets a negative percentage. Both of these make no sense.

Why does it work for votes and not for logits? Votes are never negative. But fond has a negative logit, and it cancels almost all of la in the total. So before we divide, we have to get rid of the negative numbers.

*On the board: On the left, an election with 60, 30 and 10 votes, and 60 ÷ 100 = 60%. On the right, 3.70 + 0.02 − 3.52 − 0.02 = 0.18, then la 3.70 ÷ 0.18 = 20.56 = 2,056% and fond −3.52 ÷ 0.18 = −19.56 = −1,956%, both crossed out. The −3.52 is ringed and joined to 3.70 with “cancels”. Then “first remove the negative numbers”.*

## 4. Getting rid of the negative numbers

What is the simplest way to do that? We can just remove the minus signs. But then fond, the worst choice, becomes 3.52, almost the same as la. So that can't be right.

We can also change every negative number to zero. But then END and fond both become zero, although END was far better than fond. This is the same problem we had with clipping, where different numbers came out the same.

So we need a function that always gives a positive number, and gives a bigger number for a bigger logit. We have already used one like that. When we built tanh, we took e to the power z. It was always positive, and it kept growing with z. Another number above 1, such as 2, would also do this. But e is the usual choice, because it makes the calculations simpler when we train the network.

*On the board: Three columns beside the logits. “Remove the minus” gives 3.70, 0.02, 3.52, 0.02, with 3.52 crossed out. “Change to zero” gives 3.70, 0.02, 0, 0, with the two zeros ringed and crossed out. Then “what we need” with “always positive” and “bigger logit, bigger number”. Then the curve of eᶻ, always above zero and rising, with e ≈ 2.718.*

## 5. Calculating the probabilities

So let's take e to the power of each logit. For la, e to the power 3.70 is about 40.45. Glace and END have logits very close to zero, so both come out close to 1. The logit of fond is far below zero, so it becomes very small, only 0.03. But it is still positive, and it is still the lowest.

Now we can divide by the total, just as we did with the votes. The total is 42.48, and la has 40.45 of it, so la gets 95.2 percent. Glace gets 2.4 percent, END gets 2.3, and fond gets only 0.1.

So now we have the answer to our question. The network is 95 percent sure about la.

*On the board: A table with a row for each choice and the columns “logit”, “e to the power of the logit”, “divide by the total” and “probability”. la 3.70, 40.45, 40.45 ÷ 42.48 = 0.952, 95.2%. glace 0.02, 1.02, 1.02 ÷ 42.48 = 0.024, 2.4%. fond −3.52, 0.03, 0.03 ÷ 42.48 = 0.001, 0.1%. END −0.02, 0.98, 0.98 ÷ 42.48 = 0.023, 2.3%. Under the second column, 40.45 + 1.02 + 0.03 + 0.98 = 42.48. Under the last column, 100%. Then a bar for each probability.*

## 6. The softmax formula

These two steps, the power and then the division, are together called softmax. We can write them as one formula, and it works for any number of choices.

Why this name? A plain max would pick la, give it everything, and give the others nothing. Softmax also gives the most to the highest logit. But it is softer, because the others still get a small share. So we can see not only which word won, but also by how much.

*On the board: The formula, probability of a word = e to the power of its logit ÷ the sum of e to the power of all the logits. Below it, the formula filled in for la, e³·⁷⁰ ÷ (e³·⁷⁰ + e⁰·⁰² + e⁻³·⁵² + e⁻⁰·⁰²) = 40.45 ÷ 42.48 = 0.952. Then two sets of bars side by side, “max” with 100%, 0, 0, 0 and “softmax” with 95.2%, 2.4%, 0.1%, 2.3%.*

## 7. The gap between two logits

La is ahead of glace by less than 4 in the logits. But in probability, it is about forty times bigger. Where does such a big difference come from?

It comes from the power. Every time a logit goes up by 1, e to that power gets multiplied by e, which is about 2.7. If it goes up by 2, it is multiplied by e twice, so it becomes more than 7 times bigger. So a small lead in the logits becomes a big lead in the probabilities.

This is why the gap between two logits matters, and not the logits themselves. If we add 10 to all four of them, every power is multiplied by the same number. That number is also in the total, so it cancels, and the probabilities stay the same.

*On the board: A lead of 1, 2 and 3 in the logits, with e¹ = 2.72, e² = 7.39 and e³ = 20.09 times under them, and a bar for each. Then la and glace, 3.70 − 0.02 = 3.68, and e³·⁶⁸ = 39.6 times, with 95.2% ÷ 2.4% = 39.7 above. Then the four logits with 10 added, 13.70, 10.02, 6.48 and 9.98, and “every power × e¹⁰, the total × e¹⁰” with the two e¹⁰ crossed out and the same four percentages.*

## 8. When the network is not sure

So a small gap should mean that the network is not sure. Let's check that with the close race we started with. La still has 3.70, but this time glace has 3.60. What does softmax give us?

The gap is only 0.1, so the two powers are close, 40.45 for la and 36.60 for glace. After dividing by the new total, la gets 51.8 percent and glace gets 46.9. La still wins, and its logit is the same 3.70. But now the network is only about 52 percent sure.

Real networks are in this position very often, because many words can fit in the same place. ChatGPT also uses softmax to choose each next word. But it usually doesn't just take the highest one. It picks a word at random, using the probabilities as the chances. So a word with 47 percent is picked about 47 times out of 100. That is one reason why the same question can give you different answers.

*On the board: The same table with glace at 3.60, la 40.45, glace 36.60, fond 0.03, END 0.98, total 78.06, and la 40.45 ÷ 78.06 = 51.8%, glace 36.60 ÷ 78.06 = 46.9%, fond 0.0%, END 1.3%. Beside it, the bars for “la is far ahead”, 95.2% and 2.4%, and for “a close race”, 51.8% and 46.9%. Then the bars for picking a word by its probability, and the same question leading to two different answers.*

## 9. Softmax at every time step

Our decoder is simpler, and it always takes the word with the highest probability. Softmax comes right after the logits, at every time step. So let's put it into the full translation.

At the first time step, la gets 95 percent. The same two steps on the other logits give about 95 percent to glace, then to fond, and then to END, where the decoder stops. So the network was sure at every time step of la glace fond.

*On the board: The whole chain from the last video, the encoder with ice and melts, then the decoder with four time steps. Above each decoder box, “logits”, then “softmax”, then the winner with its probability, la 95.2%, glace 94.8%, fond 94.9% and END 94.9%. Below it, a table with the four logits of each time step from the last video, their powers and the totals. la 40.45 ÷ 42.48, glace 36.97 ÷ 39.00, fond 37.71 ÷ 39.73 and END 37.71 ÷ 39.74.*

## 10. What comes next

These probabilities come from the logits, and the logits come from the weights in our matrices. But how does training find weights that make the right word win? We will see that when we train this network ourselves in Google Colab.

*On the board: The matrices U, W and V with question marks in them, and an arrow from “training”. Then “Coming up: train it in Google Colab”.*
