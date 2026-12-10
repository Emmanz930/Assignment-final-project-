# Assignment-final-project-
Telco churn
##Now to split data into test and train NOW to prevent data leakage
#install.packages("caret", dependencies = TRUE)
library(caret)
#install.packages(c("ModelMetrics", "recipes", "pROC"), dependencies = TRUE)

# Merge  "No internet service" and "No phone service" as "No"
#This was causing aliased co effecient error, no service is essentially a no
clean_data <- clean_data %>%
  mutate(across(
    c(OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies),
    ~ factor(ifelse(. == "No internet service", "No", as.character(.)))
  )) %>%
  mutate(
    MultipleLines = factor(ifelse(MultipleLines == "No phone service", "No", as.character(MultipleLines)))
  )





set.seed(1)
trainIndex <- createDataPartition(clean_data$Churn,
                                  p = 0.7,
                                  list = FALSE,
                                  times = 1)

train_data <- clean_data[trainIndex, ]
test_data  <- clean_data[-trainIndex, ]
###########################################################################
#part 2 GLM/LOGISTICS
#pairs plot with co variates to see if there is multicolinearlty. Numeric = covariates
pairs(train_data[sapply(train_data, is.numeric)])
#High multicolinearilty
# find  Pearson correlation matrix on the training set
cor_matrix <- cor(train_data[, c("tenure", "MonthlyCharges", "TotalCharges")])
print(round(cor_matrix, 3))

#tenure and total charges have a high correlation of 0.828
#monthly charges and total charges have a somewhat high correlation of 0.655
#  Fit full GLM
glm_full <- glm(Churn ~ ., data = train_data, family = binomial)

#   I pick the best model by AIC 
glm_best <- step(glm_full, direction = "backward", trace = FALSE)
library(car)
# summary & VIF of the winning GLM 
summary(glm_best)
vif(glm_best)
#inflation between tenure and charges
#total charges = tenure x monthly charges

#remove total charges
glm_no_total <- update(glm_best, . ~ . - TotalCharges)

#Compare AIC and check VIFs 
cat("AIC with TotalCharges:   ", AIC(glm_best), "\n")
cat("AIC without TotalCharges:", AIC(glm_no_total), "\n")
print(vif(glm_no_total))
#inflation between tenure and charges
#total charges = tenure x monthly charges

#remove total charges
glm_no_total <- update(glm_best, . ~ . - TotalCharges)

#Compare AIC and check VIFs 
cat("AIC with TotalCharges:   ", AIC(glm_best), "\n")
cat("AIC without TotalCharges:", AIC(glm_no_total), "\n")
print(vif(glm_no_total))

# View clean coefficients & Odds Ratios(include in report and powerpoint)
summary(glm_no_total)
round(exp(coef(glm_no_total)), 3)




anova(glm_no_total, glm_best, test = "Chisq")
# null hypothesis is:
#(H0: Including TotalCharges does not significantly improve model fit.
#(H1: Including TotalCharges significantly improves model fit.
#High correlation but nshould not remove total charges
#Since: p=0.0004553 < 0.05
#also aic goes higher without total charges



#Predictions with TotalCharges
prob_with <- predict(glm_best, newdata = test_data, type = "response")

# Predictions without TotalCharges
prob_without <- predict(glm_no_total, newdata = test_data, type = "response")

comparison <- data.frame(
  With_TotalCharges = prob_with,
  Without_TotalCharges = prob_without
)

plot(
  comparison$With_TotalCharges,
  comparison$Without_TotalCharges,
  main = "Predicted Probabilities: With vs Without TotalCharges",
  xlab = "With TotalCharges",
  ylab = "Without TotalCharges",
  pch = 19,
  col = "blue"
)

abline(0, 1, col = "red", lwd = 2)
library(pROC)

roc_with <- roc(test_data$Churn, prob_with,
                levels = c("No", "Yes"))

roc_without <- roc(test_data$Churn, prob_without,
                   levels = c("No", "Yes"))

auc(roc_with)
auc(roc_without)

plot(roc_with, col = "blue",
     main = "ROC Curve Comparison")

plot(roc_without, col = "red", add = TRUE)

legend("bottomright",
       legend = c("With TotalCharges", "Without TotalCharges"),
       col = c("blue", "red"),
       lwd = 2)
#Since aic is favouring keeping total charges and ROC curve is very similar, then i am choosing to keep it

predicted_churn <- factor(
  ifelse(prob_with >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)
actual_churn <- test_data$Churn

confusionMatrix(
  predicted_churn,
  actual_churn,
  positive = "Yes"
)
#accuracy = 0.8112
#1,385 customers were correctly predicted to stay.
#325 customers were correctly predicted to churn.
#235 customers actually churned, but the model predicted they would stay.
#163 customers actually stayed, but the model predicted they would churn.


#install.packages("tree")
library(tree)

# Fit a classification tree to predict customer churn
tree_model <- tree(Churn ~ ., data = train_data)

# Display model summary
set.seed(1)
summary(tree_model)
#What my tree model
## The decision tree selected Contract, MonthlyCharges,
# InternetService and tenure as useful variables for predicting churn.
# It created 6 final groups of customers, with a training
# misclassification rate of 21.14%. but not on the test data
#Misclassification error rate: 0.2114 = 1041 / 4924 


#now plot
# Display the decision tree
plot(tree_model)
text(tree_model, pretty = 0)
#now plot
# Display the decision tree
plot(tree_model)
text(tree_model, pretty = 0)

#test accuracy on testing data
# Predict customer churn using the test data
tree_predictions <- predict(
  tree_model,
  newdata = test_data,
  type = "class"
)

# Compare predictions with the actual results
tree_results <- confusionMatrix(
  tree_predictions,
  test_data$Churn,
  positive = "Yes"
)

tree_results
#accuracy of 0.7932
##############################################################################
#start deep learning method
#part 4 Neural Network / Deep Learning
library(keras3)
library(caret)
library(pROC)

set.seed(1)
keras3::set_random_seed(1)

#convert churn to 0 and 1
y_train <- ifelse(train_data$Churn == "Yes", 1, 0)
y_test  <- ifelse(test_data$Churn == "Yes", 1, 0)

#turn factors into dummy variables (same approach as ISLR lab)
x_train <- model.matrix(Churn ~ . - 1, data = train_data)
x_test  <- model.matrix(Churn ~ . - 1, data = test_data)

#take 20% of train data for validation so test_data stays unseen
val_idx <- createDataPartition(y_train, p = 0.2, list = FALSE)

x_val <- x_train[val_idx, ]
y_val <- y_train[val_idx]

x_sub <- x_train[-val_idx, ]
y_sub <- y_train[-val_idx]

#scale using only training mean and sd to prevent data leakage
x_sub  <- scale(x_sub)
x_val  <- scale(x_val, center = attr(x_sub, "scaled:center"), scale = attr(x_sub, "scaled:scale"))
x_test <- scale(x_test, center = attr(x_sub, "scaled:center"), scale = attr(x_sub, "scaled:scale"))

# hidden layers with 16 units and relu, sigmoid output for binary churn
model_nn <- keras_model_sequential(input_shape = ncol(x_sub)) %>%
  layer_dense(units = 16, activation = "relu") %>%
  layer_dense(units = 16, activation = "relu") %>%
  layer_dense(units = 1, activation = "sigmoid")

summary(model_nn)

model_nn %>% compile(
  optimizer = "rmsprop",
  loss = "binary_crossentropy",
  metrics = c("accuracy")
)

history <- model_nn %>% fit(
  x_sub,
  y_sub,
  epochs = 30,
  batch_size = 64,
  validation_data = list(x_val, y_val)
)

plot(history)

#test predictions and confusion matrix at 0.5 threshold
nn_prob <- as.numeric(predict(model_nn, x_test))

nn_pred <- factor(
  ifelse(nn_prob >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)

nn_results <- confusionMatrix(
  nn_pred,
  test_data$Churn,
  positive = "Yes"
)

nn_results

#ROC curve and AUC to compare with GLM and tree
roc_nn <- roc(test_data$Churn, nn_prob, levels = c("No", "Yes"))
auc(roc_nn)
plot(roc_nn, col = "darkgreen", main = "Neural Network ROC Curve")





