def train_model(
    model,
    X_train,
    y_train,
    X_valid,
    y_valid,
    epochs=10,
    batch_size=64,
    callbacks=None,
):
    """Entraîne le modèle et vérifie son résultat sur la validation."""
    if callbacks is None:
        callbacks = []

    return model.fit(
        X_train,
        y_train,
        validation_data=(X_valid, y_valid),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
    )
