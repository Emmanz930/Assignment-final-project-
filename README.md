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

