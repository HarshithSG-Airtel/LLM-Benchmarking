# Chapter 27: Pre-Transformer ML — The Road We Traveled

---

## A Single Neuron

Frank Rosenblatt was a psychologist at Cornell Aeronautical Laboratory in 1957. His boss thought he was wasting time. The military wanted guidance systems and weapon trajectories, not theories about how bees learn to identify flowers. But Rosenblatt had an idea: take the basic structure of a biological neuron — inputs, weights, threshold, output — and build it out of 35770 photo cells and potentiometers.

That machine was called the Perceptron. It could recognize simple geometric shapes. And it started a revolution.

The mathematics was disarmingly simple. A single perceptron computes:

```python
def perceptron(x, weights, bias, threshold=0):
    activation = dot(x, weights) + bias
    return 1 if activation >= threshold else 0
```

Input vector. Weighted sum. Threshold. Binary output. It could learn to draw a straight line between two classes of data. That was it. That was all it could do. XOR — the simplest non-linearly-separable problem — broke it.

Marvin Minsky and Seymour Papert published *Perceptrons* in 1969, a mathematically rigorous demolition of the field. They proved what researchers already suspected: a single-layer perceptron is fundamentally incapable of solving problems that aren't linearly separable. The book sold out. Funding evaporated. The first AI Winter began.

The flaw wasn't the perceptron itself. The flaw was the architecture. Add a second layer, and suddenly the model can represent any decision boundary. But nobody knew how to train the second layer.

---

## Backpropagation — The Missing Algorithm

The perceptron couldn't learn multi-layer functions because there was no algorithm to tell the earlier layers what to adjust. The output layer knew whether it was wrong. The hidden layer had no idea.

The mathematics of solving this problem existed for decades. Alexandre Lippmann had described the chain rule applied to neural networks in 1970. But nobody implemented it. The computational cost was prohibitive on the hardware of the time.

Then came 1986. Rumelhart, Hinton, and Williams published "Learning representations by back-propagating errors" in *Nature*. They demonstrated that you could train multi-layer networks by computing gradients through the chain rule, propagating error from output back to input.

```python
# The chain rule, conceptually:
# If y = f(g(h(x))), then dy/dx = dy/dg * dg/dh * dh/dx

backprop:
  forward pass: compute output, measure error
  backward pass: for each layer (deepest → shallowest):
    gradient = local_derivative * upstream_gradient
    weights -= learning_rate * gradient
```

Simple. Elegant. Revolutionary. And still, the problem persisted.

---

## The Vanishing Gradient

Backpropagation introduced a new problem that was worse than the old one: deep networks couldn't train. Not because backprop was wrong. Because the chain rule, applied repeatedly across many layers, multiplied small gradients together until they vanished.

Consider a network with 10 layers. Each layer's weight matrix produces a gradient around 0.5. After 10 layers of backpropagation, that gradient is `0.5^10 = 0.00098`. The earliest layers barely learn. The gradient has evaporated.

```
Layer 10: gradient = 1.0     ← learns fast
Layer  9: gradient = 0.5     ← learns okay
Layer  8: gradient = 0.25    ← slowing down
Layer  7: gradient = 0.125   ← barely learning
Layer  6: gradient = 0.062   ← almost nothing
...
Layer  1: gradient = 0.00098 ← frozen
```

The sigmoid and tanh activations, the standard choices, made this worse. Their derivatives are bounded between 0 and 0.25 (sigmoid) or 0 and 1 (tanh). Every layer you add multiplies these small numbers together. Deep networks were mathematically impossible to train.

The field was stuck. Networks with 2-3 layers worked. Networks with 10+ layers didn't. The solution required two independent breakthroughs that arrived decades apart: ReLU activations and residual connections. But those belong to the transformer story.

For now, researchers turned to architectures that didn't need depth to work: recurrent networks and convolutional networks.

---

## RNNs — The Memory Architecture

The human brain doesn't process information in isolated snapshots. It maintains state. When you read this sentence, your understanding depends on what came before. A feedforward network — perceptron or multilayer perceptron — has no memory. Feed it the same input, it always produces the same output.

The Recurrent Neural Network solved this by adding a hidden state that persists across time steps:

```python
rnn:
  h_t = tanh(W_x * x_t + W_h * h_{t-1} + b)
  y_t = W_o * h_t + b_o
```

At each time step `t`, the network takes the current input `x_t` and the previous hidden state `h_{t-1}`, computes a new hidden state `h_t`, and produces an output `y_t`. That hidden state carries information forward. It's memory.

The beauty is that the same weights are reused at every time step. This is called weight sharing, and it means the network can process sequences of any length with the same parameters. Process 10 tokens? Same weights. Process 1000 tokens? Same weights.

This was perfect for language. Language is sequential. Each word depends on the ones before it. RNNs could theoretically model this dependency, step by step.

---

## LSTMs — Gated Memory

RNNs had a fatal flaw. The hidden state was a simple function of the current input and the previous state, passed through tanh. Over long sequences, important information got overwritten. The network forgot.

If you tried to translate a sentence like "The **cat**, which had wandered through the garden, climbed over the fence, and hid behind the old oak tree near the river, finally **slept**" — the RNN needed to know that the verb "slept" agrees with "cat", not "river". By the time it reached "slept", the information about "cat" had been diluted through dozens of matrix multiplications.

Jürgen Schmidhuber and Sepp Hochreiter solved this in 1997 by building gates into the recurrent unit. Their Long Short-Term Memory network, the LSTM, maintained a separate cell state that could either preserve information across many time steps or forget it, controlled by learned gates:

```python
lstm:
  forget_gate   = sigmoid(W_f * [x_t, h_{t-1}])     # what to discard
  input_gate    = sigmoid(W_i * [x_t, h_{t-1}])     # what to learn
  cell_candidate = tanh(W_c * [x_t, h_{t-1}])       # new info
  output_gate   = sigmoid(W_o * [x_t, h_{t-1}])     # what to output

  c_t = forget_gate * c_{t-1} + input_gate * cell_candidate
  h_t = output_gate * tanh(c_t)
```

The key innovation was the cell state `c_t`. It's updated by a simple addition, not a matrix multiplication. This creates a "highway" for information to flow through the network without being distorted by non-linear activations. The forget gate controls whether old information is preserved. The input gate controls whether new information is stored.

It worked dramatically better. LSTMs could maintain coherence over hundreds of time steps. They became the backbone of machine translation, speech recognition, text generation, and sentiment analysis for the next 15 years.

Google Translate switched to LSTM-based neural translation in 2016. The improvement was so dramatic that Google quietly dropped their entire phrase-based statistical translation system overnight and switched to LSTM within 48 hours. Translation quality jumped noticeably. Users noticed. Nobody understood why one Tuesday in September, Google Translate just got better.

But LSTMs had a fundamental limitation. They were sequential. Each time step depends on the previous one. You can't compute time step 100 until you've computed time steps 1 through 99.

And in an era built on parallelism, sequential computation is death.

---

## CNNs — The Parallel Alternative

While LSTMs dominated sequence processing, Convolutional Neural Networks were having their own revolution in a different domain.

CNNs replaced fully-connected layers with convolutions — small filter windows that slide across the input, computing localized features:

```python
# A 2D convolution, conceptually:
for i in range(input_height - kernel_size + 1):
    for j in range(input_width - kernel_size + 1):
        output[i, j] = sum(input[i:i+k, j:j+k] * kernel)
```

In images, this was perfect. A 3x3 filter can detect edges, textures, corners — local features that don't depend on the entire image. Stack convolutional layers hierarchically, and deeper layers learn to combine local features into global understanding: edges become textures, textures become object parts, object parts become objects.

The progression was swift and spectacular:

- **LeNet-5 (1998):** 22,000 parameters. Recognized handwritten digits.
- **AlexNet (2012):** 60M parameters. Won ImageNet by a landslide (16% vs 26% error). Proved deep CNNs could work, given enough data and GPU acceleration.
- **VGG (2014):** 138M parameters. Stacked 16 layers of tiny 3x3 filters. Showed that depth matters.
- **ResNet (2015):** 23 layers to 152 layers. Introduced residual connections — the innovation that would later become standard in transformers. Allowed training of networks hundreds of layers deep.

The key insight of ResNet was simple but devastating: instead of trying to learn a transformation `H(x)`, learn the residual `H(x) - x`, so the actual output is `F(x) + x`. If the optimal transformation is close to identity, the network can easily learn `F(x) ≈ 0`. This solved the vanishing gradient problem that had plagued deep networks for decades. Gradients could flow directly through the skip connections.

```python
# ResNet block:
output = activation(F(x)) + x    # identity shortcut
```

CNNs could train deep. They could parallelize across spatial dimensions. They dominated computer vision for a decade.

Could they do language?

Yoon Kim tried in 2014 with his Convolutional Neural Network for Sentence Classification. Yoon Kim's idea was to treat a sentence as a 1D image — each word is a "pixel" (actually a word embedding vector), and convolutional filters slide across the word sequence to capture n-gram features. It worked. Sort of. It was fast. It was parallelizable. It could classify sentiment and extract entities.

But CNNs had a fundamental mismatch for language. The receptive field — the portion of the input any given output can "see" — grows linearly with depth. A 10-layer CNN with kernel size 3 can only see a window of 21 tokens centered on each position. To see the whole sentence, you need many more layers. And each convolution captures local patterns, not long-range dependencies.

In the sentence "The **bank** was flooded because the **rain** fell heavily for days", understanding why the bank flooded requires connecting "bank" with "rain" and "flooded". In the sentence "The **bank** raised interest rates after the **Fed** met", the same word "bank" means something completely different. CNNs struggle with these disambiguations because they're inherently local.

Language requires global context. Every word can potentially depend on every other word. CNNs approximate this with deep stacks of localized filters. It's a compromise. And it showed in performance: CNN-based language models were fast but limited.

---

## Why Neither Could Scale

Here's where the story converges with our own work. Both architectures hit the same wall from different directions:

**RNNs/LSTMs:** Perfect for sequential data. Terrible at parallelization. Training on a sequence of length N requires N sequential steps on the GPU. GPUs excel at parallel matrix multiplication. LSTMs gave GPUs something to do one step at a time. Wasted compute. Impossible to train efficiently on long sequences.

**CNNs:** Highly parallelizable. Perfect for GPU utilization. But unable to capture long-range dependencies efficiently. The receptive field bottleneck meant you either go very deep (vanishing gradients, compute cost) or accept limited context windows.

Both architectures were constrained by the hardware. LSTMs couldn't use GPUs well because they're inherently sequential. CNNs used GPUs efficiently but couldn't represent the types of dependencies that language requires. The hardware was the bottleneck. The algorithms were adapting to the hardware, not the other way around.

When Vaswani et al. published "Attention Is All You Need" in 2017, they proposed an architecture that was simultaneously perfectly parallelizable AND globally connected. Every token could attend to every other token in a single matrix multiplication. GPUs loved it. Language loved it.

Everything that came before — the perceptron, backpropagation, the vanishing gradient, the LSTM gate, the residual connection — was preparing the field for this moment. The transformer didn't invent any of its components. It assembled existing ideas in a way that finally matched both the mathematics of language and the architecture of parallel hardware.

But before we get to the transformer itself, there's one more era to cover: the encoder-decoder models that introduced attention as a mechanism for connecting two sequences. This was the direct intellectual ancestor of self-attention. And it's where the concept of "paying attention" to different parts of the input was born.

---

**🏛️ Historical Sidebar — The AI Winters**

The story of neural networks before the transformer is a story of interrupted momentum. There were two distinct periods where research dried up, funding disappeared, and practitioners left the field:

**First AI Winter (1974-1980):** Triggered by Minsky & Papert's *Perceptrons* (1969) and the DARTMOUTH conference fallout. The Lighthill Report (1973) in the UK led to government funding being cut. Many researchers switched to symbolic AI — rule-based systems, expert systems, logic. The field survived, but barely.

**Second AI Winter (1987-1993):** The expert systems boom of the early 1980s collapsed. Japanese competition in hardware pushed up prices of dedicated AI machines. The Lisp Machine market evaporated. Neural network research was considered a fringe pursuit.

Between these winters and the transformer revolution lies a period of slow, steady accumulation backprop worked, backprop was proven useful, but it was RNNs and LSTMs that carried the field forward from 1997 through 2017. Twenty years of incremental progress. The attention mechanism was introduced in 2014. The transformer came in 2017. The explosion happened in 2018.

What made the difference? Three things converged around 2017: GPU hardware finally had enough memory and compute to handle the massive matrix operations attention required. Web-scraped datasets grew large enough that bigger models could actually learn more from the data. And the attention mechanism itself — the algorithmic breakthrough that made parallel, global-context architectures possible.

---

**👤 The Human Story — Geoffrey Hinton**

Geoffrey Hinton was a student of Donald Norman at the University of Edinburgh. Norman was a cognitive scientist who believed that human cognition was a form of computation. Hinton absorbed this idea. Then in his mid-30s, Hinton switched fields from psychology to neural networks. It was considered a career mistake.

In the late 1980s, when backpropagation was being rediscovered, Hinton was a central figure. He and Terry Sejnowski trained a network to recognize handwritten digits in 1987. It was considered a minor result. Today, that network is seen as one of the foundational experiments in deep learning.

Hinton spent decades arguing that large neural networks were the right approach to AI, even when the consensus was that symbolic methods were the future. He joined Google in 2013. Google gave him $15 million and 12,000 GPUs to build a neural network that could listen to audio and transcribe it. It worked. The results were so good that Google rolled it out to its search platform. Overnight, speech recognition errors dropped by 50%.

Hinton won the Turing Award in 2018. The prize money was $1 million, split with Yann LeCun and Yoshua Bengio. Together, these three are called the "Godfathers of AI." Hinton left Google in 2023, citing growing concern that AI technology was too dangerous. The man who spent his career building the technology was among its most vocal critics in his later years.

The irony is that Hinton never predicted the transformer. His work was on restricted Boltzmann machines, deep belief networks, and capsule networks. The transformer came from a different lineage. But his decades-long advocacy for large-scale neural networks created the intellectual climate in which the transformer could be taken seriously.

---

**🕳️ Technical Rabbit Hole — Why the Vanishing Gradient Happens**

The vanishing gradient isn't a bug. It's the chain rule doing exactly what it's supposed to do. Consider the gradient of the loss with respect to a weight in layer `k` of an `L`-layer network:

```
∂L/∂W(k) = ∂L/∂a(L) * ∂a(L)/∂a(L-1) * ... * ∂a(k+1)/∂a(k) * ∂a(k)/∂W(k)
```

Each term `∂a(i+1)/∂a(i)` is the derivative of the activation function, multiplied by the weight matrix. For sigmoid, `σ'(z) = σ(z)(1 - σ(z))`, which is at most `0.25`. For tanh, `tanh'(z) = 1 - tanh²(z)`, which is at most `1.0`.

If you have 20 layers, and each term averages `0.5`, the product is `0.5^20 ≈ 10^-6`. The gradient at the first layer is one-millionth of what it should be. The weights barely move. The network can't learn long-range dependencies.

There are three solutions to this problem, and modern AI uses all three:

1. **ReLU:** `f(x) = max(0, x)`. The derivative is `1` for positive inputs. No multiplication by small numbers. Gradients flow freely.

2. **Residual connections:** The skip connection `output = F(x) + x` means the gradient can flow directly through the identity path, bypassing the non-linear weights entirely.

3. **Layer normalization:** Dividing activations by their standard deviation keeps the gradients in a numerically stable range, preventing them from blowing up or vanishing.

The transformer uses all three. Every transformer block has ReLU (or GELU) activations, residual connections, and layer normalization. It's not an accident. It's the hard-won solution to a 30-year problem.

---

## Cross-Links

- See [Chapter 29](book_IV_ch29_transformer_paper.md) for the transformer architecture that finally solved all these problems
- See [Chapter 18](book_III_ch18_tokenization.md) for how tokenization connects to the pre-training pipeline
- See [Chapter 30](book_IV_ch30_positional_encoding.md) for how positional encoding evolved from the transformer's first attempt
- See [Chapter 34](book_V_ch34_moores_law.md) for why GPUs exist and how they enabled the transformer era

## References

- Rosenblatt, F. (1958). "The Perceptron: A probabilistic model for information storage and organization in the brain." *Psychological Review*, 65(6), 386–408.
- Minsky, M. & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.
- Rumelhart, D., Hinton, G., & Williams, R. (1986). "Learning representations by back-propagating errors." *Nature*, 323, 533–536.
- Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory." *Neural Computation*, 9(8), 1735–1780.
- LeCun, Y. et al. (1998). "Gradient-based learning applied to document recognition." *Proceedings of the IEEE*, 86(11), 2278–2324.
- Krizhevsky, A., Sutskever, I., & Hinton, G. (2012). "ImageNet Classification with Deep Convolutional Neural Networks." *NeurIPS*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). "Deep Residual Learning for Image Recognition." *CVPR*.
- Kim, Y. (2014). "Convolutional Neural Networks for Sentence Classification." *EMNLP*.
