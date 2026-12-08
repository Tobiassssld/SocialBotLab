from sklearn.metrics import f1_score, average_precision_score

def evaluate_predictions(y_true, y_pred, bot_scores):

    bot_f1 = f1_score(
        y_true,
        y_pred,
        pos_label="bot",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    y_true_binary = (y_true == "bot").astype(int)

    bot_ap = average_precision_score(
        y_true_binary,
        bot_scores
    )

    return {
        "bot_f1": bot_f1,
        "macro_f1": macro_f1,
        "bot_ap": bot_ap
    }