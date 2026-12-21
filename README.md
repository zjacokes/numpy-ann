# Revisiting my Tiny ImageNet classifier

In 2023 I submitted a neural network for a numerical optimization course at UVA. I reported that I’d trained it with Adam. Three years later I read through the code again and found that every weight update had come from plain stochastic gradient descent.

The model reached about 7.5% test accuracy (best epoch; final epoch = 6.4%) on Tiny ImageNet, a 200-class image classification task. The loss went down during training, so at the time I had little reason to suspect the optimizer.

## Where the weights changed

In [the original model](v1/src/model.py), `backward()` updated the weights before returning the gradients. Then `update_parameters_adam()` computed the Adam step and discarded the updated values. That explains why the model kept learning even though Adam had no effect.

The quickest way to see the bug is to inspect one weight matrix twice in the original training loop. Given a model and a batch, try this on the first step:

```python
model.forward(X_batch)
before = model.W1.copy()
grads = model.backward(X_batch, y_batch)
after_backward = model.W1.copy()
model.update_parameters_adam(*grads, t=1)

print("Changed during backward:", not np.array_equal(before, after_backward))
print("Changed during Adam:", not np.array_equal(after_backward, model.W1))
```

In the original implementation, the first check should print `True` and the second `False`. A gradient check by itself can miss this bug. The derivatives can be correct even when the optimizer never writes its update back to the model.

## The second attempt

I kept the three hidden layers (512, 256 and 128 units) and moved the parameter updates into [separate optimizers](v2/src/optim.py). I also reshuffled the data each epoch, used a larger image pool, and added dropout, random horizontal flips and a cosine learning-rate schedule.

| Run | Optimizer used | Epochs run | Test accuracy |
| --- | --- | ---: | ---: |
| 2023 submission | SGD | 100 | ~7.5% |
| 2026 rebuild | Adam | 150 | 14.76% |
| 2026 rebuild | Nesterov accelerated gradient | 94 | 12.18% |

The original submission used the full 100,000-image set. The rebuild started from the same 100,000 images but used a new train/validation/test split. I can compare the two optimizers within the rebuild, but I can’t tell how much of the change since 2023 came from fixing Adam alone.

## Run it

Use Python 3.9 or later. Download and unpack [Tiny ImageNet](http://cs231n.stanford.edu/tiny-imagenet-200.zip) in the repository root so the data are under `tiny-imagenet-200/`.

```bash
python -m pip install -r v2/requirements.txt
python v2/tests/gradient_check.py
python v2/src/train.py --optimizer adam --epochs 150 --batch-size 128
python v2/src/train.py --optimizer nag --epochs 150 --batch-size 128
```

The gradient check compares the hand-written derivatives with Autograd. The training commands set the same epoch budget for both optimizers. Early stopping can end a run sooner.

The [original submission](v1/) includes the exploratory notebook and course report. The [rebuild](v2/) contains the revised training code, tests and training logs. The dataset and trained weights are excluded from version control.