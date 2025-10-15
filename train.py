from tensorflow.keras.optimizers import Adam
from d_gen import create_generators
from model import create_model

train_generator, test_generator = create_generators('train_thermal', 'test_thermal')

model = create_model()

model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

model.fit(train_generator, epochs=10, validation_data=test_generator)

model.save('thermal_fatigue_model.h5')
print("Model saved as thermal_fatigue_model.h5")
