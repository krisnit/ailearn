# How Training Finds the Right Weights: video script

The narration of [the video](video.mp4), with a note on what the board shows in each part.

## 1. How training finds the right weights

Hello. In the last video, our network translated ice melts as fond glace la, because its weights were random. Now we will see how training finds the right weights, using the same network.

*On the board: only the title, "How Training Finds the Right Weights".*

## 2. Which weights should change?

Let's look at the very first word. START went into the decoder, and softmax gave a probability to each of the five words. The correct word was la, but it got only 0.16, and fond got the most.

So we know what is wrong with the answer. But the answer came from the weights, and our small network already has 49 of them. Which ones should change? Should each one go up or down, and by how much? This is the question that training has to answer.

*On the board: START, the decoder and the five words with their probabilities, 0.1598, 0.1641, 0.2151, 0.3669 and 0.0941. la is ringed in green as the correct word, and fond in red as the chosen one. Below, the count of the weights: encoder 14, decoder 35, together 49.*

## 3. Learning from a correct answer

To say that an answer is wrong, we need the correct one next to it. So a network learns from pairs, a sentence and its correct translation. A real translator is trained on millions of such pairs. We want to follow every step, so we will use only one, ice melts and la glace fond.

Now we need a way to measure how wrong the network is. We could just check if it chose the right word. But suppose we change a weight, and the probability of la goes from 0.16 to 0.30. That is better, but fond may still be the highest, so our check would say wrong both times. It can't tell us that we are moving in the right direction.

*On the board: the pair "ice melts" and "la glace fond". Below, two bar charts of the five words, before and after. la grows from 0.16 to 0.30 and fond is still the highest. Both have the same red cross.*

## 4. The loss

So instead of checking the choice, we look at the probability of the correct word. We want a number that is 0 when this probability is 1, and that grows as the probability falls.

The simplest idea is to subtract the probability from 1. But compare a probability of 0.01 with 0.0001. The second network gives the correct word a hundred times less chance, and yet both would get almost the same number, close to 1.

We need something that keeps growing when the probability gets very small, and the logarithm does that. We have already used e to the power of a number. The natural logarithm, written as ln, goes the other way. We give it the result, and it tells us what the power was.

For numbers between 0 and 1, ln is negative, so we put a minus sign in front of it. This gives us a number called the loss. A sure and correct answer has a loss of 0. For la, with its probability of 0.16, the loss is 1.81. This way of measuring is called the cross-entropy loss.

*On the board, two slides. First, a table with the columns "probability of the correct word" and "1 − probability", with 0.01 giving 0.99 and 0.0001 giving 0.9999. Then "e to the power −1.8075 = 0.1641" and "ln(0.1641) = −1.8075" as a pair of opposite arrows, the formula loss = −ln(probability of the correct word), and the curve with the points 1 → 0, 0.5 → 0.69, 0.1641 → 1.81 and 0.01 → 4.61.*

## 5. The loss of the whole sentence

That was only the first word. The decoder has four words to get right, which are la, glace, fond and END, so we measure the loss at each time step.

But there is one difference from translating. When we translate, the word that the decoder chose becomes the next input. If we did that here, fond would go in where la should be, and one early mistake would spoil every step after it. So in training, we always give it the correct word as the next input. This is called teacher forcing.

Now we have four losses, and their average is 1.65. This one number tells us how good all 49 weights are together. The smaller it is, the more probability the correct words are getting. So training means changing the weights until the loss is small.

*On the board: four decoder steps in a row. The inputs are START, la, glace and fond. The correct words are la, glace, fond and END, with their probabilities 0.1641, 0.1793, 0.2374 and 0.1924, and the losses 1.81, 1.72, 1.44 and 1.65. Below, (1.8075 + 1.7185 + 1.4381 + 1.6481) ÷ 4 = 1.6531.*

## 6. The gradient of one weight

How do we make it smaller? Let's start with just one weight and only the loss of the first word. We take the weight 0.13 from the output weight matrix, in the row for la.

We increase this weight by a tiny amount, 0.01, keep all the others the same, and run the network again. The loss goes down a little, from 1.8075 to 1.8001. Now we divide the change in the loss by the change in the weight, and we get minus 0.74. This is called the gradient of that weight.

The gradient tells us two things. The minus sign says that when this weight goes up, the loss goes down, so we should increase it. And the size says how strongly the loss reacts to this weight.

The other weight in the same row has a gradient of 0.62. It is positive, so this time a bigger weight means a bigger loss, and we should decrease it.

*On the board: the output weight matrix with its real values, and 0.13 in the row for la is ringed. Below, the weight 0.1331 → 0.1431, the loss 1.8075 → 1.8001, and −0.0074 ÷ 0.01 = −0.74. Then a small table of the two weights: −0.74, increase it, and 0.62, decrease it.*

## 7. Gradient descent

Imagine that you are standing on a hill in thick fog, and you want to get down to the valley. You can't see it, but you can feel which way the ground slopes under your feet. So you take a small step downhill, feel the ground again, and take the next step.

Here, the height of the hill is the loss, and where you stand is decided by the weights. The gradient is the slope under your feet. It tells us which way is up, so we subtract it to go down. That is why this method is called gradient descent.

But we don't subtract the whole gradient. It describes the slope only at the point where we are now, and a big step could carry us past the valley. So we first multiply it by a number that we choose, called the learning rate. Let's take 0.5. With the gradient of the first word, our weight would go from 0.13 to 0.50.

*On the board, two slides. First, a hill with a person in fog and small steps down to the valley, with the height labelled "loss" and the ground labelled "weights". Then the formula new weight = old weight − learning rate × gradient, and under it 0.13 − 0.5 × (−0.74) = 0.50.*

## 8. Too many weights to try one by one

So we can improve one weight. But to find its gradient, we had to run the network once more, and we have 49 weights. That is 49 extra runs before we can take a single step. A large language model has billions of weights, so it would need billions of runs for one small step.

We need all the gradients together, without testing the weights one by one. This is what backpropagation does. It starts from the loss and works backwards through the network.

*On the board: 49 weights with 49 runs, then "billions of weights, billions of runs". Below, the path hidden state → logits → probabilities → loss in black, with a red arrow going back from the loss.*

## 9. Starting from the logits

Just before the loss, softmax turned the logits into probabilities. So we first ask how the loss reacts to each logit. When softmax and the cross-entropy loss are used together, the calculus gives a very short answer. Each word has a target, the probability it should have had. That is 1 for the correct word and 0 for all the others. The gradient of a logit is its probability minus this target. So if a word already has the probability it should have, its gradient is 0 and nothing needs to change.

For la, that is minus 0.84, so its logit should go up. All the others are positive, so they should come down. Among those, fond has the biggest gradient, 0.37. It is the wrong word that the network was most sure about, so it is pushed down the most.

*On the board: three columns for START, la, glace, fond and END. The probabilities, minus the targets 0, 1, 0, 0, 0, give the gradients of the logits, 0.16, −0.84, 0.22, 0.37 and 0.09. An up arrow is next to la, and down arrows are next to the others.*

## 10. From the logits back to the weights

But we can't change a logit directly. It is calculated from the weights, so we go one more step back. Let's return to our weight in the row for la. In that row, it was multiplied by the first number of the hidden state, 0.89. So when the weight changes by a tiny amount, the logit changes by 0.89 of that amount.

Now we have two links. The weight changes the logit, and the logit changes the loss. To get the effect of the weight on the loss, we multiply the two. This is called the chain rule. And look at what we get, minus 0.74. This is the same gradient that we found by changing the weight and running the network again. But this time, we didn't have to run it again. The other weight in the row works the same way with the second number of the hidden state, and we get its 0.62 too.

*On the board: the chain weight → logit of la → loss. Under the first link, "0.89, the first number of s1", and under the second, "−0.84, the gradient of the logit". Below, 0.8877 × (−0.8359) = −0.742, and (−0.7364) × (−0.8359) = 0.616, with arrows to the two gradients found earlier and "the same". On the side, s1 as a column, 0.8877 and −0.7364.*

## 11. Going back through the whole network

Every other weight works in the same way. From the logits, we go back to the hidden state, then through tanh to the decoder's own weights and embeddings. From there we reach the context vector, and that takes us into the encoder, first to melts and then to ice. At each stage, we multiply by the effect of that one stage.

The same weights are used at every time step, so a weight gets a gradient from each of those steps, and they are added together. Our loss is the average of four losses, so this total is also divided by four. Because we are going back through the time steps, this is called backpropagation through time.

So we go through the network once to get the loss, and once backwards to get the gradients of all 49 weights.

*On the board: the whole network from ice and melts to the four losses. Black arrows go forward, and then red arrows are drawn backwards, stage by stage, as the voice names them. On W_h, the gradients from several time steps are joined with plus signs. Below, "1 run forward + 1 run back = 49 gradients".*

## 12. Repeating the steps

Now every weight takes its small step downhill, all at the same time, using the average loss of the four words. The average loss falls from 1.65 to 1.35. The correct words are getting more probability now, but they are not the highest yet, so the translation is still wrong.

So we do it again with the new weights. We run the network, measure the loss, go back to find the gradients, and update the weights. After three updates, we let it translate ice melts on its own, and it writes la glace fond for the first time. After a hundred, every correct word has a probability of about 0.96, and the loss is only 0.04. Of course, this network has seen only one sentence, so this is the only one it can translate.

Remember our question, which weights should change, in which direction and by how much? The gradient answers it for every weight, and nobody had to choose a single one by hand.

*On the board: a circle of four steps, run the network, measure the loss, backpropagate, update the weights. Beside it, the real loss curve with the points 1.65 at the start, 1.35 after 1 update, 1.03 after 3 and 0.04 after 100. Under the points, the translations: "fond glace la" at the start and "la glace fond" after 3 and after 100.*

## 13. What comes next

We chose 0.5 as the learning rate, but we didn't check if it was a good choice. In the next video, we will train this network ourselves in Google Colab, and see what different learning rates do.

*On the board: "learning rate = 0.5?" and three small loss curves, too small, good and too large.*
