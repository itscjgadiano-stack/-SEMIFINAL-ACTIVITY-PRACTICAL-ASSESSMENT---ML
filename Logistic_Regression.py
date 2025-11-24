import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

z = 1.89   # example
prob = sigmoid(z)
print("Probability:", prob)

# Classification decision
if prob >= 0.5:
    print("Predicted class: 1")
else:
    print("Predicted class: 0")
