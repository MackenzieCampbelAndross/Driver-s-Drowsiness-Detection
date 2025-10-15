from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_generators(train_dir, test_dir, target_size=(224, 224), batch_size=32):
    train_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary'
    )
    
    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        test_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary'
    )
    
    return train_gen, test_gen
