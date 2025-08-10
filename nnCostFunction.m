function [J grad] = nnCostFunction(nn_params, ...
                                   input_layer_size, ...
                                   hidden_layer_size, ...
                                   num_labels, ...
                                   X, y, lambda)
%NNCOSTFUNCTION Implements the neural network cost function for a two layer
%neural network which performs classification
%   [J grad] = NNCOSTFUNCTON(nn_params, hidden_layer_size, num_labels, ...
%   X, y, lambda) computes the cost and gradient of the neural network. The
%   parameters for the neural network are "unrolled" into the vector
%   nn_params and need to be converted back into the weight matrices. 
% 
%   The returned parameter grad should be a "unrolled" vector of the
%   partial derivatives of the neural network.
%

% Reshape nn_params back into the parameters Theta1 and Theta2, the weight matrices
% for our 2 layer neural network
Theta1 = reshape(nn_params(1:hidden_layer_size * (input_layer_size + 1)), ...
                 hidden_layer_size, (input_layer_size + 1));

Theta2 = reshape(nn_params((1 + (hidden_layer_size * (input_layer_size + 1))):end), ...
                 num_labels, (hidden_layer_size + 1));

% Setup some useful variables
m = size(X, 1);
         
% You need to return the following variables correctly 
J = 0;
Theta1_grad = zeros(size(Theta1));
Theta2_grad = zeros(size(Theta2));

% ====================== YOUR CODE HERE ======================
% Instructions: You should complete the code by working through the
%               following parts.
%
% Part 1: Feedforward the neural network and return the cost in the
%         variable J. After implementing Part 1, you can verify that your
%         cost function computation is correct by verifying the cost
%         computed in ex4.m
%

% I want to vectorize the cost function so I first generate y with zero or
% 1 vector
y_temp = repmat(1:num_labels, m, 1);
y_zeroOne = y_temp == y; %y_zeroONe 5000 x 10

z2 = [ones(m, 1) X] * Theta1';
a2 = sigmoid(z2);
a3 = sigmoid([ones(m, 1) a2] * Theta2'); %h2 5000 x 10

J_mat=(-y_zeroOne .* (log(a3))) - ((1 - y_zeroOne) .* (log(1 - a3)));
J_noReg = (1/m) * sum(sum(J_mat));

reg = (lambda / (2*m))*(sum(sum(Theta1(:,2:end).^2))+sum(sum(Theta2(:,2:end).^2)));
J = J_noReg + reg;

%
% Part 2: Implement the backpropagation algorithm to compute the gradients
%         Theta1_grad and Theta2_grad. You should return the partial derivatives of
%         the cost function with respect to Theta1 and Theta2 in Theta1_grad and
%         Theta2_grad, respectively. After implementing Part 2, you can check
%         that your implementation is correct by running checkNNGradients
%
%         Note: The vector y passed into the function is a vector of labels
%               containing values from 1..K. You need to map this vector into a 
%               binary vector of 1's and 0's to be used with the neural network
%               cost function.
%
%         Hint: We recommend implementing backpropagation using a for-loop
%               over the training examples if you are implementing it for the 
%               first time.


% 1. Delta
Delta_1 = zeros(size(Theta1));
Delta_2 = zeros(size(Theta2));

% one sample test
% h2 size(5000 x 10)
% Get the h and y, setting up.
for s = 1:m
    a1_k = [1 X(s,:)]'; %%%ここから
    a2_k = [1 a2(s,:)]';
    a3_k = a3(s,:)';
    y_k = y_zeroOne(s,:)';
    z2_k = z2(s,:)';
    
    Theta2_noBias = Theta2(:, 2:end);
    
    % 2. Get the layer k delta
    delta3_k = a3_k - y_k;

    % 3. For the hidden layer l = 2
    delta2_k = (Theta2_noBias' * delta3_k) .* sigmoidGradient(z2_k);
  
    % 4. Accumulate %ここから shape is not right? Delta_1 needs be size(2x3)
    % Since its a. I need to add ones.
    Delta_1 = Delta_1 + delta2_k * a1_k';
    Delta_2 = Delta_2 + delta3_k * a2_k';

end
Theta1_grad = (1/m)*Delta_1;
Theta2_grad = (1/m)*Delta_2;
%grad = [Theta1_grad(:); Theta2_grad(:)];


% Part 3: Implement regularization with the cost function and gradients.
%
%         Hint: You can implement this around the code for
%               backpropagation. That is, you can compute the gradients for
%               the regularization separately and then add them to Theta1_grad
%               and Theta2_grad from Part 2.
%

Theta1_grad(:, 2:end) = Theta1_grad(:, 2:end) + ((lambda / m) .* Theta1(:, 2:end));
Theta2_grad(:, 2:end) = Theta2_grad(:, 2:end) + ((lambda / m) .* Theta2(:, 2:end));

grad = [Theta1_grad(:); Theta2_grad(:)];













% -------------------------------------------------------------

% =========================================================================

% Unroll gradients
grad = [Theta1_grad(:) ; Theta2_grad(:)];


end
