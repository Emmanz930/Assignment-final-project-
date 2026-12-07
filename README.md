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
