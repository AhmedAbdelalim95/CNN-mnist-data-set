from tensorflow.keras import optimizers, datasets,layers
import tensorflow as tf
#Split the data 
((x_train,y_train),(x_test,y_test))=datasets.mnist.load_data()

# Reshape the images to include the channel dimension (28x28x1) for CNN input

x_train=x_train.reshape(60000,28,28,1)
x_test=x_test.reshape(10000,28,28,1)

# Normalize the image pixel values to the range [0, 1] for faster and more stable training
x_train=x_train.astype ('float32')/255
x_test=x_test.astype ('float32')/255

# Convert class vectors (labels) to one-hot encoded format for categorical classification
y_train=tf.keras.utils.to_categorical(y_train)
y_test=tf.keras.utils.to_categorical(y_test)

from tensorflow.keras  import Sequential, activations

model=Sequential()
model.add (layers.Conv2D(filters =32 ,kernel_size=5,strides=1,padding ='same',activation =tf.nn.relu,input_shape=(28,28,1)))
model.add (layers.MaxPooling2D(pool_size=(2,2),strides=1,padding ='valid'))

model.add (layers.Conv2D(filters =64 ,kernel_size=3,strides=1,padding ='same',activation =tf.nn.relu))
model.add (layers.MaxPooling2D(pool_size=(2,2),strides=1,padding ='valid'))

model.add(layers.Flatten())
model.add (layers.Dense(units=128,activation=tf.nn.relu))
model.add (layers.Dense(units=10,activation=tf.nn.softmax))

#compile model
model.compile(loss='categorical_crossentropy',optimizer='adam',metrics=['accuracy'])

#model fit
hist=model.fit(x_train,y_train,epochs=10,batch_size=128,validation_data=(x_test,y_test))

# Display a summary of the model architecture, including layers, output shapes, and number of parameters
model.summary()


import matplotlib.pyplot as plt

plt.plot(hist.history['accuracy'])
plt.plot(hist.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()
