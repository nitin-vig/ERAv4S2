import os
import numpy as np
from flask import Flask, render_template, request, url_for
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

# ========== Flask setup ==========
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
MODEL_FOLDER = "models"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)


# ========== CNN model (with convolution layers) ==========
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)   # 1→8 channels
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)  # 8→16 channels
        self.fc1 = nn.Linear(16 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ========== Fully Connected model (no convolution) ==========
class FullyConnectedModel(nn.Module):
    def __init__(self):
        super(FullyConnectedModel, self).__init__()
        # Flatten 28x28 image to 784 neurons
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.flatten(x, 1)  # Flatten immediately
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


# ========== Architecture visualization functions ==========
def create_cnn_architecture_diagram():
    """Create a visual diagram of the CNN architecture."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    
    # Colors
    input_color = '#e3f2fd'
    conv_color = '#ffcdd2'
    pool_color = '#c8e6c9'
    fc_color = '#fff3e0'
    output_color = '#f3e5f5'
    
    # Layer positions
    layers = [
        {'name': 'Input\n28×28×1', 'x': 1, 'color': input_color, 'width': 2, 'height': 4},
        {'name': 'Conv1\n28×28×8', 'x': 3, 'color': conv_color, 'width': 2, 'height': 4},
        {'name': 'ReLU', 'x': 5, 'color': conv_color, 'width': 1, 'height': 1},
        {'name': 'Pool1\n14×14×8', 'x': 6, 'color': pool_color, 'width': 2, 'height': 3},
        {'name': 'Conv2\n14×14×16', 'x': 8, 'color': conv_color, 'width': 2, 'height': 4},
        {'name': 'ReLU', 'x': 10, 'color': conv_color, 'width': 1, 'height': 1},
        {'name': 'Pool2\n7×7×16', 'x': 11, 'color': pool_color, 'width': 2, 'height': 2},
        {'name': 'Flatten\n784', 'x': 13, 'color': fc_color, 'width': 1.5, 'height': 1},
        {'name': 'FC1\n128', 'x': 14.5, 'color': fc_color, 'width': 1.5, 'height': 1.5},
        {'name': 'FC2\n10', 'x': 16, 'color': output_color, 'width': 1.5, 'height': 1},
    ]
    
    # Draw layers
    for i, layer in enumerate(layers):
        rect = patches.Rectangle(
            (layer['x'], 4 - layer['height']/2), 
            layer['width'], 
            layer['height'],
            linewidth=2,
            edgecolor='black',
            facecolor=layer['color'],
            alpha=0.8
        )
        ax.add_patch(rect)
        
        # Add text
        ax.text(layer['x'] + layer['width']/2, 4, 
                layer['name'], 
                ha='center', va='center', 
                fontsize=10, fontweight='bold')
        
        # Add arrows between layers
        if i < len(layers) - 1:
            next_layer = layers[i + 1]
            ax.arrow(layer['x'] + layer['width'], 4, 
                    next_layer['x'] - (layer['x'] + layer['width']) - 0.1, 0,
                    head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # Add title and labels
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 8)
    ax.set_title('CNN Architecture: Convolutional Neural Network', fontsize=16, fontweight='bold', pad=20)
    ax.text(9, 7, 'Spatial Information Preserved → Feature Maps → Classification', 
            ha='center', fontsize=12, style='italic')
    
    # Add parameter count
    ax.text(9, 0.5, 'Total Parameters: ~50K (Weight Sharing)', 
            ha='center', fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    
    ax.axis('off')
    
    # Save the diagram
    filename = os.path.join(RESULT_FOLDER, "cnn_architecture.png")
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight", pad_inches=0.1, dpi=150)
    plt.close()
    
    return "cnn_architecture.png"


def create_fc_architecture_diagram():
    """Create a visual diagram of the FC architecture."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    
    # Colors
    input_color = '#e3f2fd'
    fc_color = '#fff3e0'
    output_color = '#f3e5f5'
    
    # Layer positions
    layers = [
        {'name': 'Input\n28×28×1', 'x': 1, 'color': input_color, 'width': 2, 'height': 4},
        {'name': 'Flatten\n784', 'x': 3, 'color': fc_color, 'width': 1.5, 'height': 1},
        {'name': 'FC1\n512', 'x': 4.5, 'color': fc_color, 'width': 2, 'height': 3},
        {'name': 'ReLU', 'x': 6.5, 'color': fc_color, 'width': 1, 'height': 0.5},
        {'name': 'FC2\n256', 'x': 7.5, 'color': fc_color, 'width': 2, 'height': 2.5},
        {'name': 'ReLU', 'x': 9.5, 'color': fc_color, 'width': 1, 'height': 0.5},
        {'name': 'FC3\n128', 'x': 10.5, 'color': fc_color, 'width': 2, 'height': 2},
        {'name': 'ReLU', 'x': 12.5, 'color': fc_color, 'width': 1, 'height': 0.5},
        {'name': 'FC4\n10', 'x': 13.5, 'color': output_color, 'width': 2, 'height': 1},
    ]
    
    # Draw layers
    for i, layer in enumerate(layers):
        rect = patches.Rectangle(
            (layer['x'], 4 - layer['height']/2), 
            layer['width'], 
            layer['height'],
            linewidth=2,
            edgecolor='black',
            facecolor=layer['color'],
            alpha=0.8
        )
        ax.add_patch(rect)
        
        # Add text
        ax.text(layer['x'] + layer['width']/2, 4, 
                layer['name'], 
                ha='center', va='center', 
                fontsize=10, fontweight='bold')
        
        # Add arrows between layers
        if i < len(layers) - 1:
            next_layer = layers[i + 1]
            ax.arrow(layer['x'] + layer['width'], 4, 
                    next_layer['x'] - (layer['x'] + layer['width']) - 0.1, 0,
                    head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # Add title and labels
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.set_title('FC Architecture: Fully Connected Network', fontsize=16, fontweight='bold', pad=20)
    ax.text(8, 7, 'Spatial Information Lost → Global Feature Combination → Classification', 
            ha='center', fontsize=12, style='italic')
    
    # Add parameter count
    ax.text(8, 0.5, 'Total Parameters: ~2M (No Weight Sharing)', 
            ha='center', fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
    
    ax.axis('off')
    
    # Save the diagram
    filename = os.path.join(RESULT_FOLDER, "fc_architecture.png")
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight", pad_inches=0.1, dpi=150)
    plt.close()
    
    return "fc_architecture.png"


def create_comparison_architecture_diagram():
    """Create a side-by-side comparison of both architectures."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    
    # Colors
    input_color = '#e3f2fd'
    conv_color = '#ffcdd2'
    pool_color = '#c8e6c9'
    fc_color = '#fff3e0'
    output_color = '#f3e5f5'
    
    # CNN Architecture (Left)
    cnn_layers = [
        {'name': 'Input\n28×28×1', 'x': 1, 'color': input_color, 'width': 1.5, 'height': 3},
        {'name': 'Conv1\n28×28×8', 'x': 2.5, 'color': conv_color, 'width': 1.5, 'height': 3},
        {'name': 'Pool1\n14×14×8', 'x': 4, 'color': pool_color, 'width': 1.5, 'height': 2.5},
        {'name': 'Conv2\n14×14×16', 'x': 5.5, 'color': conv_color, 'width': 1.5, 'height': 3},
        {'name': 'Pool2\n7×7×16', 'x': 7, 'color': pool_color, 'width': 1.5, 'height': 2},
        {'name': 'FC1\n128', 'x': 8.5, 'color': fc_color, 'width': 1.5, 'height': 1.5},
        {'name': 'FC2\n10', 'x': 10, 'color': output_color, 'width': 1.5, 'height': 1},
    ]
    
    for i, layer in enumerate(cnn_layers):
        rect = patches.Rectangle(
            (layer['x'], 4 - layer['height']/2), 
            layer['width'], 
            layer['height'],
            linewidth=2,
            edgecolor='black',
            facecolor=layer['color'],
            alpha=0.8
        )
        ax1.add_patch(rect)
        
        ax1.text(layer['x'] + layer['width']/2, 4, 
                layer['name'], 
                ha='center', va='center', 
                fontsize=9, fontweight='bold')
        
        if i < len(cnn_layers) - 1:
            next_layer = cnn_layers[i + 1]
            ax1.arrow(layer['x'] + layer['width'], 4, 
                    next_layer['x'] - (layer['x'] + layer['width']) - 0.1, 0,
                    head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0, 8)
    ax1.set_title('CNN Architecture', fontsize=14, fontweight='bold')
    ax1.text(6, 7, 'Spatial Information Preserved', ha='center', fontsize=10, style='italic')
    ax1.text(6, 0.5, '~50K Parameters', ha='center', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax1.axis('off')
    
    # FC Architecture (Right)
    fc_layers = [
        {'name': 'Input\n28×28×1', 'x': 1, 'color': input_color, 'width': 1.5, 'height': 3},
        {'name': 'Flatten\n784', 'x': 2.5, 'color': fc_color, 'width': 1.5, 'height': 1},
        {'name': 'FC1\n512', 'x': 4, 'color': fc_color, 'width': 1.5, 'height': 2.5},
        {'name': 'FC2\n256', 'x': 5.5, 'color': fc_color, 'width': 1.5, 'height': 2},
        {'name': 'FC3\n128', 'x': 7, 'color': fc_color, 'width': 1.5, 'height': 1.5},
        {'name': 'FC4\n10', 'x': 8.5, 'color': output_color, 'width': 1.5, 'height': 1},
    ]
    
    for i, layer in enumerate(fc_layers):
        rect = patches.Rectangle(
            (layer['x'], 4 - layer['height']/2), 
            layer['width'], 
            layer['height'],
            linewidth=2,
            edgecolor='black',
            facecolor=layer['color'],
            alpha=0.8
        )
        ax2.add_patch(rect)
        
        ax2.text(layer['x'] + layer['width']/2, 4, 
                layer['name'], 
                ha='center', va='center', 
                fontsize=9, fontweight='bold')
        
        if i < len(fc_layers) - 1:
            next_layer = fc_layers[i + 1]
            ax2.arrow(layer['x'] + layer['width'], 4, 
                    next_layer['x'] - (layer['x'] + layer['width']) - 0.1, 0,
                    head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 8)
    ax2.set_title('FC Architecture', fontsize=14, fontweight='bold')
    ax2.text(5, 7, 'Spatial Information Lost', ha='center', fontsize=10, style='italic')
    ax2.text(5, 0.5, '~2M Parameters', ha='center', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
    ax2.axis('off')
    
    # Add overall title
    fig.suptitle('Architecture Comparison: CNN vs Fully Connected Network', 
                 fontsize=16, fontweight='bold', y=0.95)
    
    # Save the diagram
    filename = os.path.join(RESULT_FOLDER, "architecture_comparison.png")
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight", pad_inches=0.1, dpi=150)
    plt.close()
    
    return "architecture_comparison.png"


# ========== Training functions ==========
def train_model(model, train_loader, epochs=5, model_name="model"):
    """Train a model on MNIST dataset."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if i % 100 == 99:
                print(f'Epoch {epoch + 1}, Batch {i + 1}, Loss: {running_loss / 100:.4f}')
                running_loss = 0.0
    
    # Save the trained model
    torch.save(model.state_dict(), os.path.join(MODEL_FOLDER, f"{model_name}.pth"))
    print(f"Model {model_name} trained and saved!")
    return model


def load_or_train_models():
    """Load pre-trained models or train them if they don't exist."""
    cnn_path = os.path.join(MODEL_FOLDER, "cnn_model.pth")
    fc_path = os.path.join(MODEL_FOLDER, "fc_model.pth")
    
    # Load MNIST dataset
    transform = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # CNN Model
    if os.path.exists(cnn_path):
        print("Loading pre-trained CNN model...")
        cnn_model = CNNModel()
        cnn_model.load_state_dict(torch.load(cnn_path, map_location='cpu'))
    else:
        print("Training CNN model...")
        cnn_model = CNNModel()
        cnn_model = train_model(cnn_model, train_loader, epochs=3, model_name="cnn_model")
    
    # FC Model
    if os.path.exists(fc_path):
        print("Loading pre-trained FC model...")
        fc_model = FullyConnectedModel()
        fc_model.load_state_dict(torch.load(fc_path, map_location='cpu'))
    else:
        print("Training FC model...")
        fc_model = FullyConnectedModel()
        fc_model = train_model(fc_model, train_loader, epochs=3, model_name="fc_model")
    
    return cnn_model, fc_model


# ========== Utility functions ==========
def save_feature_maps(tensor, prefix, max_channels=6):
    """Save feature maps from convolution layers."""
    imgs = []
    for i in range(min(max_channels, tensor.shape[0])):
        filename = os.path.join(RESULT_FOLDER, f"{prefix}_{i}.png")
        arr = tensor[i].detach().cpu().numpy()
        plt.figure(figsize=(4, 4))
        plt.imshow(arr, cmap="viridis")
        plt.title(f"Channel {i}")
        plt.axis("off")
        plt.savefig(filename, bbox_inches="tight", pad_inches=0.1)
        plt.close()
        imgs.append(f"{prefix}_{i}.png")
    return imgs


def save_layer_activations(activations, prefix, title):
    """Save activations from fully connected layers."""
    filename = os.path.join(RESULT_FOLDER, f"{prefix}.png")
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(activations)), activations)
    plt.title(title)
    plt.xlabel("Neuron Index")
    plt.ylabel("Activation Value")
    plt.savefig(filename, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    return f"{prefix}.png"


def analyze_cnn_model(image_path, model):
    """Analyze CNN model step by step."""
    results = {}
    
    # Load and preprocess image
    img = Image.open(image_path).convert("L")
    transform = T.Compose([T.Resize((28, 28)), T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
    x = transform(img).unsqueeze(0)
    results["input"] = image_path
    
    # Conv1 layer
    x1 = model.conv1(x)
    conv1_imgs = save_feature_maps(x1[0], "conv1")
    results["conv1"] = conv1_imgs
    
    # Conv1 + ReLU
    x1_relu = F.relu(x1)
    conv1_relu_imgs = save_feature_maps(x1_relu[0], "conv1_relu")
    results["conv1_relu"] = conv1_relu_imgs
    
    # Conv1 + ReLU + Pool
    x1_pool = model.pool(x1_relu)
    conv1_pool_imgs = save_feature_maps(x1_pool[0], "conv1_pool")
    results["conv1_pool"] = conv1_pool_imgs
    
    # Conv2 layer
    x2 = model.conv2(x1_pool)
    conv2_imgs = save_feature_maps(x2[0], "conv2")
    results["conv2"] = conv2_imgs
    
    # Conv2 + ReLU + Pool
    x2_relu = F.relu(x2)
    x2_pool = model.pool(x2_relu)
    conv2_pool_imgs = save_feature_maps(x2_pool[0], "conv2_pool")
    results["conv2_pool"] = conv2_pool_imgs
    
    # Flatten + FC layers
    x_flat = torch.flatten(x2_pool, 1)
    fc1 = model.fc1(x_flat)
    fc1_img = save_layer_activations(fc1[0].detach().cpu().numpy(), "cnn_fc1", "CNN FC1 (128 neurons)")
    results["fc1"] = fc1_img
    
    fc1_relu = F.relu(fc1)
    fc2 = model.fc2(fc1_relu)
    probs = F.softmax(fc2, dim=1)[0].detach().cpu().numpy()
    fc2_img = save_layer_activations(probs, "cnn_fc2", "CNN Final Predictions (0-9)")
    results["fc2"] = fc2_img
    
    return results


def analyze_fc_model(image_path, model):
    """Analyze fully connected model step by step."""
    results = {}
    
    # Load and preprocess image
    img = Image.open(image_path).convert("L")
    transform = T.Compose([T.Resize((28, 28)), T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
    x = transform(img).unsqueeze(0)
    results["input"] = image_path
    
    # Flatten immediately
    x_flat = torch.flatten(x, 1)
    flat_img = save_layer_activations(x_flat[0].detach().cpu().numpy(), "fc_input", "FC Input (784 flattened pixels)")
    results["input_flat"] = flat_img
    
    # FC1 layer
    fc1 = model.fc1(x_flat)
    fc1_img = save_layer_activations(fc1[0].detach().cpu().numpy(), "fc_fc1", "FC1 (512 neurons)")
    results["fc1"] = fc1_img
    
    # FC1 + ReLU
    fc1_relu = F.relu(fc1)
    fc1_relu_img = save_layer_activations(fc1_relu[0].detach().cpu().numpy(), "fc_fc1_relu", "FC1 + ReLU (512 neurons)")
    results["fc1_relu"] = fc1_relu_img
    
    # FC2 layer
    fc2 = model.fc2(fc1_relu)
    fc2_img = save_layer_activations(fc2[0].detach().cpu().numpy(), "fc_fc2", "FC2 (256 neurons)")
    results["fc2"] = fc2_img
    
    # FC2 + ReLU
    fc2_relu = F.relu(fc2)
    fc2_relu_img = save_layer_activations(fc2_relu[0].detach().cpu().numpy(), "fc_fc2_relu", "FC2 + ReLU (256 neurons)")
    results["fc2_relu"] = fc2_relu_img
    
    # FC3 layer
    fc3 = model.fc3(fc2_relu)
    fc3_img = save_layer_activations(fc3[0].detach().cpu().numpy(), "fc_fc3", "FC3 (128 neurons)")
    results["fc3"] = fc3_img
    
    # FC3 + ReLU + FC4
    fc3_relu = F.relu(fc3)
    fc4 = model.fc4(fc3_relu)
    probs = F.softmax(fc4, dim=1)[0].detach().cpu().numpy()
    fc4_img = save_layer_activations(probs, "fc_fc4", "FC Final Predictions (0-9)")
    results["fc4"] = fc4_img
    
    return results


def create_comparison_visualization(cnn_results, fc_results):
    """Create side-by-side comparison visualizations."""
    # Compare feature maps vs activations
    comparison_file = os.path.join(RESULT_FOLDER, "layer_comparison.png")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: CNN layers
    if 'conv1' in cnn_results and len(cnn_results['conv1']) > 0:
        img = plt.imread(os.path.join(RESULT_FOLDER, cnn_results['conv1'][0]))
        axes[0, 0].imshow(img)
        axes[0, 0].set_title("CNN: Conv1 Feature Map")
        axes[0, 0].axis('off')
    
    if 'conv2' in cnn_results and len(cnn_results['conv2']) > 0:
        img = plt.imread(os.path.join(RESULT_FOLDER, cnn_results['conv2'][0]))
        axes[0, 1].imshow(img)
        axes[0, 1].set_title("CNN: Conv2 Feature Map")
        axes[0, 1].axis('off')
    
    if 'fc1' in cnn_results:
        img = plt.imread(os.path.join(RESULT_FOLDER, cnn_results['fc1']))
        axes[0, 2].imshow(img)
        axes[0, 2].set_title("CNN: FC Layer")
        axes[0, 2].axis('off')
    
    # Row 2: FC layers
    if 'input_flat' in fc_results:
        img = plt.imread(os.path.join(RESULT_FOLDER, fc_results['input_flat']))
        axes[1, 0].imshow(img)
        axes[1, 0].set_title("FC: Flattened Input")
        axes[1, 0].axis('off')
    
    if 'fc1' in fc_results:
        img = plt.imread(os.path.join(RESULT_FOLDER, fc_results['fc1']))
        axes[1, 1].imshow(img)
        axes[1, 1].set_title("FC: FC1 Layer")
        axes[1, 1].axis('off')
    
    if 'fc4' in fc_results:
        img = plt.imread(os.path.join(RESULT_FOLDER, fc_results['fc4']))
        axes[1, 2].imshow(img)
        axes[1, 2].set_title("FC: Final Predictions")
        axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(comparison_file, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    
    return "layer_comparison.png"


# ========== Global model variables ==========
cnn_model = None
fc_model = None


# ========== Flask routes ==========
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["GET", "POST"])
def compare():
    global cnn_model, fc_model
    
    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Ensure models are loaded
            if cnn_model is None or fc_model is None:
                cnn_model, fc_model = load_or_train_models()
            
            cnn_model.eval()
            fc_model.eval()

            # Analyze both models
            cnn_results = analyze_cnn_model(filepath, cnn_model)
            fc_results = analyze_fc_model(filepath, fc_model)
            
            # Create comparison visualization
            comparison_img = create_comparison_visualization(cnn_results, fc_results)
            
            # Create architecture diagrams
            cnn_arch = create_cnn_architecture_diagram()
            fc_arch = create_fc_architecture_diagram()
            arch_comparison = create_comparison_architecture_diagram()

            return render_template("compare.html", 
                                 cnn_results=cnn_results, 
                                 fc_results=fc_results,
                                 comparison_img=comparison_img,
                                 cnn_architecture=cnn_arch,
                                 fc_architecture=fc_arch,
                                 architecture_comparison=arch_comparison)

    return render_template("compare.html", cnn_results=None, fc_results=None, comparison_img=None)


@app.route("/digit", methods=["GET", "POST"])
def digit():
    global cnn_model
    
    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Ensure model is loaded
            if cnn_model is None:
                cnn_model, _ = load_or_train_models()
            
            cnn_model.eval()

            results = analyze_cnn_model(filepath, cnn_model)
            
            # Create CNN architecture diagram
            cnn_arch = create_cnn_architecture_diagram()
            
            return render_template("digit.html", results=results, cnn_architecture=cnn_arch)

    return render_template("digit.html", results=None)


# ========== Initialize models on startup ==========
def initialize_models():
    """Initialize models when the app starts."""
    global cnn_model, fc_model
    print("Initializing models...")
    cnn_model, fc_model = load_or_train_models()
    print("Models initialized successfully!")


# ========== Run ==========
if __name__ == "__main__":
    initialize_models()
    app.run(host="0.0.0.0", port=5000, debug=True)
    # app.run(debug=True)
