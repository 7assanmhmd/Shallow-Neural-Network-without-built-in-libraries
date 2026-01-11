# %%
import numpy as np
import csv
import matplotlib.pyplot as plt
def DataRandomization(X1,X2,Y1,Y2):
    combined = list(zip(X1,X2,Y1,Y2))
    np.random.shuffle(combined)
    X1[:] ,X2[:] ,Y1[:] ,Y2[:] = zip(*combined)

    X1[:] = list(X1)
    X2[:] = list(X2)
    Y1[:] = list(Y1)
    Y2[:] = list(Y2)


# %%
def MinandMax_Normalization(Max,Min,elements):

    if Max == Min :
        return [0.0 for _ in range(len(elements))]
    
    return [((e - Min)/(Max - Min)) for e in elements]

def MinandMax_Denormalization(elements,Max,Min):
    return [ ((Max - Min)* (e) ) + Min for e in elements]






# %% [markdown]
# Pre-Processing

# %%

def load_data(filename):
    with open (filename, 'r',encoding='utf-8-sig') as f:
        read = csv.reader(f)
        data = list(read)

    column_head = data[0]   
    row_data = data[1:]
    missing = {col: 0 for col in column_head}

    rows =[]
    for row in row_data:
        miss = False
        for i ,value in enumerate (row):
            if value.strip() == "" or value.strip().lower() == "na" or value.strip() == "nan":
                missing[column_head[i]] += 1
                miss = True
        if not miss :
            rows.append(row)
    print("Missing values per column :")
    for col,num in missing.items():
        print(f"{col}: {num}")  

    print()

    X1 = [float(row[column_head.index('X')]) for row in rows]  
    X2 = [float(row[column_head.index('Y')]) for row in rows]
    Y1 = [float(row[column_head.index('Vx')]) for row in rows]  
    Y2 = [float(row[column_head.index('Vy')]) for row in rows]

    return X1, X2, Y1, Y2


def remove_duplicate_positions(X1, X2, Y1, Y2):
    seen_positions = set()
    X1_unique, X2_unique, Y1_unique, Y2_unique = [], [], [], []
    removed_count = 0
    
    for i in range(len(X1)):
        position = (round(X1[i], 4), round(X2[i], 4))  # Round to 4 decimals for matching
        
        if position not in seen_positions:
            seen_positions.add(position)
            X1_unique.append(X1[i])
            X2_unique.append(X2[i])
            Y1_unique.append(Y1[i])
            Y2_unique.append(Y2[i])
        else:
            removed_count += 1
    
    print(f"Duplicate position removal: Removed {removed_count} rows with duplicate (X, Y) positions")
    print(f"Remaining rows: {len(X1_unique)} (from {len(X1)})")
    
    return X1_unique, X2_unique, Y1_unique, Y2_unique
    

def split_data(X1,X2,Y1,Y2):
    
    train_size = int(np.floor(0.7*len(X1)))
    validation_size = int(np.floor(0.15*len(X1)))

    X1_train = X1[0:train_size]
    X2_train = X2[0:train_size]
    Y1_train = Y1[0:train_size]
    Y2_train = Y2[0:train_size]

    X1_validation = X1[train_size:train_size + validation_size]
    X2_validation = X2[train_size:train_size + validation_size]
    Y1_validation = Y1[train_size:train_size + validation_size]
    Y2_validation = Y2[train_size:train_size + validation_size]

    X1_test = X1[train_size + validation_size:]
    X2_test = X2[train_size + validation_size:]
    Y1_test = Y1[train_size + validation_size:]
    Y2_test = Y2[train_size + validation_size:]

    return X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test

def save_min_max(X1_train,X2_train,Y1_train,Y2_train,filename):
    max_X1_train = max(X1_train)
    max_X2_train = max(X2_train)
    max_Y1_train = max(Y1_train)
    max_Y2_train = max(Y2_train)

    min_X1_train = min(X1_train)
    min_X2_train = min(X2_train)
    min_Y1_train = min(Y1_train)
    min_Y2_train = min(Y2_train)
    with open(filename,'w') as f:
            f.write(f"Max of X1:{max_X1_train}\n")
            f.write(f"Max of X2:{max_X2_train}\n")
            f.write(f"Max of Y1:{max_Y1_train}\n")
            f.write(f"Max of Y2:{max_Y2_train}\n")

            f.write(f"Min of X1:{min_X1_train}\n")
            f.write(f"Min of X2:{min_X2_train}\n")
            f.write(f"Min of Y1:{min_Y1_train}\n")
            f.write(f"Min of Y2:{min_Y2_train}\n")
    return max_X1_train,max_X2_train,max_Y1_train,max_Y2_train,min_X1_train,min_X2_train,min_Y1_train,min_Y2_train

def load_min_max(filename):
    min_max = {}
    with open(filename,'r') as f:
            for line in f:
                if ':' in line:
                    k,value = line.strip().split(':',1)
                    k = k.strip()
                    value = float(value.strip())
                    min_max[k] = value
    max_X1_train = min_max.get("Max of X1")
    max_X2_train = min_max.get("Max of X2")
    max_Y1_train = min_max.get("Max of Y1")
    max_Y2_train = min_max.get("Max of Y2")
    min_X1_train = min_max.get("Min of X1")
    min_X2_train = min_max.get("Min of X2")
    min_Y1_train = min_max.get("Min of Y1")
    min_Y2_train = min_max.get("Min of Y2")
    return  max_X1_train,max_X2_train,max_Y1_train,max_Y2_train,min_X1_train,min_X2_train,min_Y1_train,min_Y2_train 
def normalize(X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test,max_X1_train, max_X2_train, max_Y1_train, max_Y2_train,
min_X1_train, min_X2_train, min_Y1_train, min_Y2_train):
    
    X1_train = MinandMax_Normalization(max_X1_train,min_X1_train,X1_train)
    X2_train = MinandMax_Normalization(max_X2_train,min_X2_train,X2_train)
    Y1_train = MinandMax_Normalization(max_Y1_train,min_Y1_train,Y1_train)
    Y2_train = MinandMax_Normalization(max_Y2_train,min_Y2_train,Y2_train)

    X1_validation = MinandMax_Normalization(max_X1_train,min_X1_train,X1_validation)
    X2_validation = MinandMax_Normalization(max_X2_train,min_X2_train,X2_validation)
    Y1_validation = MinandMax_Normalization(max_Y1_train,min_Y1_train,Y1_validation)
    Y2_validation = MinandMax_Normalization(max_Y2_train,min_Y2_train,Y2_validation)

    X1_test = MinandMax_Normalization(max_X1_train,min_X1_train,X1_test)
    X2_test = MinandMax_Normalization(max_X2_train,min_X2_train,X2_test)
    Y1_test = MinandMax_Normalization(max_Y1_train,min_Y1_train,Y1_test)
    Y2_test = MinandMax_Normalization(max_Y2_train,min_Y2_train,Y2_test)

    return X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test


# %% [markdown]
# Normalization

# %%
class N:
    def __init__(self,count,activation_function,Lambda):
        self.count = count   # Count is the number of inputs this neurons expects
        self.activation_function = activation_function
        self.Lambda = Lambda

        if self.activation_function == "input":  #This if condition checks if its an input neuron ,so no weights 
            self.weights = None
            
        else:
            self.weights = np.random.uniform(-1,1,count)
            
        self.X = np.zeros(count) # The input is set to be an vector of zeros of length count  
        self.output_activation = 0.0
        self.delta = 0.0
        if self.weights is None: # checks if weights are none or not to either set a random value for the instance to train 
            self.prev_weight_update = None
        
        else:
            self.prev_weight_update = np.zeros_like(self.weights)
            
    def forward_propagation(self,X):

        if (self.activation_function == "input"):
            self.output_activation = X
            return self.output_activation
        
        self.X = np.asarray(X,dtype=float)        #Input set to be a float vector for matrix multiplication
        w_sum = np.dot(self.weights,self.X) #Weighted sum calculation

        if (self.activation_function == "sigmoid"):
            
            self.output_activation =  1 / (1 + np.exp(-self.Lambda *w_sum))  #Sigmoid activation value will be an out of [-1,1]

        elif(self.activation_function == "linear"):     #A linear activation function outputs the weighted sum only
            self.output_activation =  w_sum  
        else:
            raise ValueError("Unsupported")  # This is to handle incase the user tried to try another activation function  
        return self.output_activation 
    
    def differentiation_activation(self):
        if (self.activation_function == "sigmoid"):
            return self.Lambda* self.output_activation * (1- self.output_activation)  
        else :
            return 1.0 # Incase the activation function was linear so derivative would be 1 
    
    def Backward_propagation(self,learning_rate,momentum):
        if self.activation_function == "input":
            return None
        weight_gradients = self.delta * self.X
        regularization_term =  0.00001 * self.weights
        weight_gradients += regularization_term
        update_w = learning_rate * (weight_gradients) + momentum*self.prev_weight_update
        self.weights += update_w
        self.prev_weight_update = update_w
        return self.weights * self.delta #This will return the gradient for the previous layer to help compute its backpropagation#This will return the gradient for the previous layer to help compute its backpropagation

# %%
def create_network(H):
        Ineurons = [    
                        N(1,"input",0),
                        N(1,"input",0),             #Creation of Neural Network with different length vectors set to 0 in the beginning according to its count of inputs .
                        N(1,"input",0)
                                ]
        Hneurons = [
                        N(3,"sigmoid",1) for Hneuron in range (H)
                                ]
        Oneurons = [
                        N(H+1,"sigmoid",1) for Oneuron in range (2)

                                ]
        Layers = [Ineurons ,Hneurons ,Oneurons]
        return Layers

def test(X1,X2,Y1,Y2,I,H,O):
        total_test_error = 0
        for i in range(len(X1)):    
                I[0].output_activation = X1[i]
                I[1].output_activation = X2[i]
                I[2].output_activation = 1
                        

                I_activations = [I[0].output_activation,I[1].output_activation,I[2].output_activation]

                        
        

                for neuron in H :
                                neuron.forward_propagation(I_activations)


        
        
                H_activations = [Hneuron.output_activation for Hneuron in H] + [1.0]

                for neuron in O :
                                neuron.forward_propagation(H_activations)
                                
                O_activations = [Oneuron.output_activation for Oneuron in O]
                        
                
                E1 = Y1[i] -  O_activations[0]
                E2 = Y2[i] -  O_activations[1]
                total_test_error += E1**2 + E2**2
        rms_error = np.sqrt(total_test_error / (2*len(X1)))        
        print(f"Final Test error:  {rms_error}")



# %%
def savetofile(Layers,filename):
    with open(filename,'w') as f:
        f.write(f"== Hidden layer ==\n")
        for i,neuron in enumerate(Layers[1]):    
            f.write(f"Neuron {i + 1}:{neuron.weights}\n")

        f.write(f"== Output layer ==\n")
        for i,neuron in enumerate(Layers[2]):    
            f.write(f"Neuron {i + 1}:{neuron.weights}\n")
def loadtoweights(file):
    hidden_weights = []
    output_weights = []
    c = None
    c_weights = []
    with open (file,'r') as f:
        data = f.read()
    lines = data.split('\n') 
    i=0
    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

            
        if line == "== Hidden layer ==":
                c = "Hidden"
                i +=1
                continue
        elif line == "== Output layer ==":
                c = "Output"
                i +=1
                continue
        
            
        if line.startswith("Neuron"):
                
                c_weights = []

                if ":" in line:
                    part = line.split(":",1)[1].strip().replace("[","").replace("]","").strip()
                    list = [w.strip() for w in part.split() if w.strip()]
                    c_weights.extend([float(w) for w in list])
                i+=1
                while i < len(lines):
                    next_line = lines[i].strip()
                    if not next_line or next_line.startswith("Neuron") or next_line.startswith("=="):
                        break
                    part = next_line.replace("[","").replace("]","").strip()
                    list = [w.strip() for w in part.split() if w.strip()]
                    c_weights.extend([float(w) for w in list])
                    i+=1

                if c == "Hidden":
                    hidden_weights.append(c_weights)
                    
                if c == "Output":
                    output_weights.append(c_weights)
        else:
                i += 1        
    return hidden_weights,output_weights


# %%

def learn(Patience,index,X1_T,X2_T,Y1_T,Y2_T,X1_V,X2_V,Y1_V,Y2_V,X1_test,X2_test,Y1_test,Y2_test,epochs,learning_rate,momentum,I,H,O):
        Best_epoch = 0
        rms_errors_train = []
        rms_errors_validate = []
        E = np.inf
        P = Patience  # Patience for early stopping
        PC = 0
        best_weights = None  
        
        for epoch in range (epochs):
                
                total_error_train = 0 #Set the total error train of Vy predicted with the actual to be zero at the start of each epoch

                DataRandomization(X1_T,X2_T,Y1_T,Y2_T) #Randomize the training data at each epoch

                for i in range(len(X1_T)):
            
                    I_activations = np.array([X1_T[i], X2_T[i], 1.0])
                    
                    H_activations = np.zeros(len(H) + 1)
                    for j, neuron in enumerate(H):
                        H_activations[j] = neuron.forward_propagation(I_activations)
                    H_activations[-1] = 1.0  # Add bias neuron

                    O_activations = np.zeros(len(O))
                    for j, neuron in enumerate(O):
                        O_activations[j] = neuron.forward_propagation(H_activations)
                        
                    E1_train = Y1_T[i] -  O_activations[0]  #Error between each predicted pattern and actual pattern.
                    E2_train = Y2_T[i] -  O_activations[1]

                    total_error_train += (E1_train)**2 +  (E2_train)**2    #This is tital error due to the output of two output neurons (would have been more if there were more output neurons )
                        
                    O[0].delta = E1_train * O[0].differentiation_activation()
                    O[1].delta = E2_train * O[1].differentiation_activation()
                    
                    #on top is the delta calculation to start backward propagation
                                
                                
                    for neuron in O:
                        neuron.Backward_propagation(learning_rate,momentum) #Backward Propagation for output neurons in process

                                
                    for j, Hneuron in enumerate(H):
                        backpropagated_error = sum(oneuron.delta * oneuron.weights[j] for oneuron in O) #Its now the Hidden neurons turn to calculate there deltas so we would need first 
                        Hneuron.delta = backpropagated_error * Hneuron.differentiation_activation()     #the backpropagated error from the output neurons 
                
                    for neuron in H:
                        neuron.Backward_propagation(learning_rate,momentum)  #Backward Propagation for hidden neurons in process              
                                
                

                rms_error_train = np.sqrt(total_error_train / (2*len(X1_T))  ) #This the root mean square error for each training pattern then appended to the an array of all rms error training patterns 
                
                rms_errors_train.append(rms_error_train)


                total_error_validate = 0

                for j in range(len(X1_V)):
                        I_activations = np.array([X1_V[j], X2_V[j], 1.0])

                        H_activations = np.zeros(len(H) + 1)
                        for h, neuron in enumerate(H):
                            H_activations[h] = neuron.forward_propagation(I_activations)
                        H_activations[-1] = 1.0

                        O_activations = np.zeros(len(O))
                        for o, neuron in enumerate(O):
                            O_activations[o] = neuron.forward_propagation(H_activations)
            
                        E1_val = Y1_V[j] -  O_activations[0] #Error between each predicted validation pattern and actual pattern.
                        E2_val = Y2_V[j] -  O_activations[1]
                        total_error_validate += (E1_val)**2 + (E2_val)**2
                
                rms_error_validate = np.sqrt(total_error_validate/(2*len(X1_V)))
                rms_errors_validate.append(rms_error_validate)
                


        
                
                if rms_error_validate < E:
                        E = rms_error_validate
                        Best_epoch = epoch #Each time the validation error is dedicted as the minimium error ,these weights of the neural network are saved into a file .
                        best_layers = [I,H,O]
                        PC = 0  #Ofcourse a patience variable is set to 0 to trigger that we will wait and see if there will be another minimium validation error 
                else:
                        PC += 1
                        if PC >= P :
                            print(f"Early stopping at epoch {epoch+1}")
                            
                            break
                print(f"Epoch {epoch+1}: Total Error train = {total_error_train:.4f},Total Error validate = {total_error_validate:.4f}")
        print(f"Best validation epoch = {Best_epoch}")

        # Save best weights once at the end instead of repeatedly
        if best_layers:
            savetofile(best_layers,f'neural_weights{index}.txt')
            
        plt.figure(figsize=(8,4))
        plt.plot(range(len(rms_errors_validate)),rms_errors_train,marker='o',label='Train RMS',color = 'blue')
        plt.plot(range(len(rms_errors_validate)),rms_errors_validate,marker='o',label='Validation RMS',color = 'red')
        plt.xlabel("epoch")
        plt.ylabel("Error")
        plt.title("Training and Validation RMS Errors")
        plt.grid(True)
        plt.legend()
        plt.savefig(f"plot{index}.png")   
        plt.close()    
        test(X1_test,X2_test,Y1_test,Y2_test,I,H,O)
        
        return E
def GridSearch(X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test):


    best_val_error = float("inf")
    best_model = None
    model_errors= []
    hidden_neurons = [8,10,12]
    learnning_rates = [0.04,0.08,0.1,0.3]
    momemntums = [0.3,0.5]
    Ps =[10,20,25]
    model_index = 1
    for h in hidden_neurons:
        for l in learnning_rates :
            for m in momemntums :
                for P in Ps :
                        I,H,O = create_network(h)    
                        print("\n================================================")
                        print(f"Training Model {model_index}")
                        print(f"Hidden Neurons: {h}, Learning Rate: {l}, Momentum: {m}")
                        print(f"Early stopping with patience {P}")
                        print("================================================")

                        rms_val = learn(P,model_index,X1_train,X2_train,Y1_train,Y2_train,X1_validation,X2_validation,Y1_validation,Y2_validation,X1_test,X2_test,Y1_test,Y2_test,100,l,m,I,H,O)
                        model_errors.append((rms_val))
                        if rms_val < best_val_error:
                                    best_val_error = rms_val
                                    
                                    best_model = (H, l, m, P)

                                    print(f"Validation RMS = {rms_val:.4f}")
                                    print("------------------------------------------------")
                        model_index += 1
    plt.figure(figsize=(12,6))
    plt.bar(range(1, len(model_errors) + 1), model_errors, color='skyblue')
    plt.xlabel('Model Index')
    plt.ylabel('Validation RMS Error')
    plt.title(' RMS Error for each model')
    plt.grid(axis='y',linestyle='--',alpha=0.7)
    plt.show()
    plt.savefig("GridSearchResult.png")
    print("\n\nGRID SEARCH COMPLETE!")
    print("Best Model parameter:")
    print(f"Hidden Neurons: {best_model[0]}, Learning Rate: {best_model[1]}, Momentum: {best_model[2]}, Patience: {best_model[3]}")
    print(f"Best Validation RMS: {best_val_error:.4f}")

            

# %%

def main():
    X1, X2, Y1, Y2 = load_data('/Users/hassanmohamed2002.hm2gmail.com/Desktop/AssignmentCode/AssignmentCode/ce889_dataCollectionGoodData.csv')
    
    # Remove rows with duplicate positions before splitting
    X1, X2, Y1, Y2 = remove_duplicate_positions(X1, X2, Y1, Y2)

    X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation,Y2_validation,X1_test, X2_test, Y1_test, Y2_test = split_data(X1, X2, Y1, Y2)

    max_X1_train, max_X2_train, max_Y1_train, max_Y2_train,min_X1_train, min_X2_train, min_Y1_train, min_Y2_train = save_min_max(X1_train, X2_train, Y1_train, Y2_train,"min_max_values.txt")

    X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test= normalize(X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test,max_X1_train, max_X2_train, max_Y1_train, max_Y2_train,min_X1_train, min_X2_train, min_Y1_train, min_Y2_train)
 
    X1_train,X2_train  = np.array(X1_train),np.array(X2_train)

    Y1_train,Y2_train  = np.array(Y1_train) ,np.array(Y2_train)

    X1_validation,X2_validation = np.array(X1_validation),np.array(X2_validation)

    Y1_validation,Y2_validation= np.array(Y1_validation),np.array(Y2_validation)

    X1_test, X2_test = np.array(X1_test),np.array(X2_test)

    Y1_test, Y2_test = np.array(Y1_test),np.array(Y2_test)

    GridSearch(X1_train, X2_train, Y1_train, Y2_train,X1_validation, X2_validation, Y1_validation, Y2_validation,X1_test, X2_test, Y1_test, Y2_test)

    

    


    

    
if __name__ == "__main__":
    results = main()



