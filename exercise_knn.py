import matplotlib.pyplot as plt
import numpy as np 
from collections import Counter

class KNN_Classifier:

    def __init__(self,training_images,train_labels):
        self.training_images = training_images
        self.training_labels = train_labels

    def classify_image(self,test_image,num_neighbours=1,metric='l2'):
        norm = int(metric[-1])
    
        aux = np.linalg.norm(self.training_images - test_image, ord=norm, axis = 1)

        indices = np.argpartition(aux, num_neighbours)[:num_neighbours]
        labels = self.training_labels[indices]

        prediction,votes = Counter(labels).most_common(1)[0]

        return prediction

    def classify_images(self, test_images, num_neighbors=3, metric='l2'):
        return [self.classify_image(image,num_neighbors,metric) for image in test_images]
    
    def accuracy_score(self,test_labels, test_images, num_neighbors=3, metric='l2'):
        predictions = self.classify_images(test_images, num_neighbors, metric)
        corect_preds = len([0 for prediction,label in zip(predictions,test_labels) if prediction==label])
        print(f'Accuracy for {num_neighbors}-NN and distance {metric} is {corect_preds*100/len(test_labels)}%.')
        print(f'With {corect_preds} correct predictions.\n')
        return corect_preds*100/len(test_labels)
    
    def confusion_matrix(self,test_labels, test_images, num_neighbors=3, metric='l2'):
        confusion_matrix=np.zeros((10,10))

        predictions = self.classify_images(test_images, num_neighbors, metric)
        aux = zip(test_labels,predictions)
        aux = Counter(aux)

        for classification in aux.keys():
            confusion_matrix[classification[0],classification[1]] = aux[classification]

        return confusion_matrix
        
def printConfusionMatrix(KNN,test_images,test_labels,num_neighbors=3,metric='l2'):
    confusion_KNN = KNN.confusion_matrix(
        test_labels=test_labels,
        test_images=test_images,
        num_neighbors=num_neighbors,
        metric=metric)
    
    print('Confusion Matrix')
    
    print("  ",end='')
    for i in range(10):
        print(f'   {i}',end='')
    print()

    for i in range(10):
        print(f'{i} {confusion_KNN[i,:]}')

training_images = np.load('./data/train_images.npy')
test_images = np.load('./data/test_images.npy')
training_labels = np.load('./data/train_labels.npy')
test_labels = np.load('./data/test_labels.npy')

KNN3 = KNN_Classifier(training_images,training_labels)

for i in range(1,10,2):
    printConfusionMatrix(KNN=KNN3,
                         test_images=test_images,
                         test_labels=test_labels,
                         num_neighbors=i,
                         metric='l2')

x = np.array(range(1,10,2))
y = np.array([KNN3.accuracy_score(test_labels=test_labels,test_images=test_images,num_neighbors=i) for i in x])
plt.xlabel('Number of Neighbours')
plt.ylabel('Accuracy')
plt.plot(x,y)
plt.show()

