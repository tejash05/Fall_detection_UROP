"""
create_merged_figures.py
------------------------
Create merged figure 1 and rename all figures to match LaTeX file.
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import numpy as np
import pandas as pd

# Set up paths
project_root = Path(__file__).parent
input_dir = project_root / "reports" / "graphs"
output_dir = project_root

# IEEE constants
SINGLE_COLUMN_WIDTH = 3.5
DPI = 300
LABEL_FONT_SIZE = 8
TITLE_FONT_SIZE = 9
TICK_FONT_SIZE = 7

def setup_ieee_style():
    """Configure matplotlib for IEEE paper style."""
    plt.rcParams.update({
        'font.size': LABEL_FONT_SIZE,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'axes.labelsize': LABEL_FONT_SIZE,
        'axes.titlesize': TITLE_FONT_SIZE,
        'xtick.labelsize': TICK_FONT_SIZE,
        'ytick.labelsize': TICK_FONT_SIZE,
        'legend.fontsize': TICK_FONT_SIZE,
        'figure.titlesize': TITLE_FONT_SIZE,
        'figure.dpi': DPI,
        'savefig.dpi': DPI,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })

def create_fig1_dataset_statistics():
    """Create merged figure 1 with dataset statistics."""
    print("Creating fig1_dataset_statistics.png (merged figure)...")
    
    # Load data
    data_path = project_root / "data" / "processed" / "merged_dataset.csv"
    df = pd.read_csv(data_path)
    df_adl = df[df['class'] == 0]
    df_fall = df[df['class'] == 1]
    
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE_COLUMN_WIDTH, SINGLE_COLUMN_WIDTH * 0.9))
    fig.suptitle('Dataset Statistics', fontsize=TITLE_FONT_SIZE + 1, fontweight='bold', y=0.98)
    
    COLORS = {
        'adl': '#4A90A4',
        'fall': '#7B8A8B',
    }
    
    # 1. Class distribution
    class_counts = df['class'].value_counts().sort_index()
    bars = axes[0, 0].bar(['ADL', 'Fall'], 
                          [class_counts[0], class_counts[1]], 
                          color=[COLORS['adl'], COLORS['fall']],
                          edgecolor='black', linewidth=0.5, width=0.6)
    for bar, count in zip(bars, [class_counts[0], class_counts[1]]):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{count:,}', ha='center', va='bottom', fontsize=TICK_FONT_SIZE)
    axes[0, 0].set_ylabel('Number of Samples', fontsize=LABEL_FONT_SIZE)
    axes[0, 0].set_title('Class Distribution', fontsize=TITLE_FONT_SIZE, fontweight='bold')
    axes[0, 0].set_ylim(0, max(class_counts) * 1.15)
    axes[0, 0].grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.3, color='gray')
    axes[0, 0].set_axisbelow(True)
    
    # 2. HeightWidthRatio distribution
    bins = np.linspace(df['HeightWidthRatio'].min(), df['HeightWidthRatio'].max(), 30)
    axes[0, 1].hist(df_adl['HeightWidthRatio'], bins=bins, histtype='step', 
                   linewidth=1.5, label='ADL', color=COLORS['adl'], alpha=0.8)
    axes[0, 1].hist(df_fall['HeightWidthRatio'], bins=bins, histtype='step', 
                   linewidth=1.5, label='Fall', color=COLORS['fall'], alpha=0.8)
    axes[0, 1].hist(df_adl['HeightWidthRatio'], bins=bins, alpha=0.2, 
                   color=COLORS['adl'], edgecolor='none')
    axes[0, 1].hist(df_fall['HeightWidthRatio'], bins=bins, alpha=0.2, 
                   color=COLORS['fall'], edgecolor='none')
    axes[0, 1].set_xlabel('HeightWidthRatio', fontsize=LABEL_FONT_SIZE)
    axes[0, 1].set_ylabel('Frequency', fontsize=LABEL_FONT_SIZE)
    axes[0, 1].set_title('HeightWidthRatio Distribution', fontsize=TITLE_FONT_SIZE, fontweight='bold')
    axes[0, 1].legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black', framealpha=0.9, fontsize=TICK_FONT_SIZE-1)
    axes[0, 1].grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.3, color='gray')
    axes[0, 1].set_axisbelow(True)
    
    # 3. MajorMinorRatio distribution
    bins = np.linspace(df['MajorMinorRatio'].min(), df['MajorMinorRatio'].max(), 30)
    axes[1, 0].hist(df_adl['MajorMinorRatio'], bins=bins, histtype='step', 
                   linewidth=1.5, label='ADL', color=COLORS['adl'], alpha=0.8)
    axes[1, 0].hist(df_fall['MajorMinorRatio'], bins=bins, histtype='step', 
                   linewidth=1.5, label='Fall', color=COLORS['fall'], alpha=0.8)
    axes[1, 0].hist(df_adl['MajorMinorRatio'], bins=bins, alpha=0.2, 
                   color=COLORS['adl'], edgecolor='none')
    axes[1, 0].hist(df_fall['MajorMinorRatio'], bins=bins, alpha=0.2, 
                   color=COLORS['fall'], edgecolor='none')
    axes[1, 0].set_xlabel('MajorMinorRatio', fontsize=LABEL_FONT_SIZE)
    axes[1, 0].set_ylabel('Frequency', fontsize=LABEL_FONT_SIZE)
    axes[1, 0].set_title('MajorMinorRatio Distribution', fontsize=TITLE_FONT_SIZE, fontweight='bold')
    axes[1, 0].legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black', framealpha=0.9, fontsize=TICK_FONT_SIZE-1)
    axes[1, 0].grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.3, color='gray')
    axes[1, 0].set_axisbelow(True)
    
    # 4. Feature means comparison
    features = ['HeightWidthRatio', 'MajorMinorRatio', 'BoundingBoxOccupancy', 'MaxStdXZ']
    feature_labels = ['HWR', 'MMR', 'BBO', 'MSXZ']
    adl_means = [df_adl[f].mean() for f in features]
    fall_means = [df_fall[f].mean() for f in features]
    all_values = adl_means + fall_means
    min_val = min(all_values)
    max_val = max(all_values)
    range_val = max_val - min_val
    adl_norm = [(v - min_val) / range_val if range_val > 0 else 0.5 for v in adl_means]
    fall_norm = [(v - min_val) / range_val if range_val > 0 else 0.5 for v in fall_means]
    x = np.arange(len(features))
    width = 0.35
    axes[1, 1].bar(x - width/2, adl_norm, width, label='ADL', 
                  color=COLORS['adl'], edgecolor='black', linewidth=0.5)
    axes[1, 1].bar(x + width/2, fall_norm, width, label='Fall', 
                  color=COLORS['fall'], edgecolor='black', linewidth=0.5)
    axes[1, 1].set_ylabel('Normalized Mean Value', fontsize=LABEL_FONT_SIZE)
    axes[1, 1].set_title('Feature Means Comparison', fontsize=TITLE_FONT_SIZE, fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(feature_labels, fontsize=TICK_FONT_SIZE)
    axes[1, 1].legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black', framealpha=0.9, fontsize=TICK_FONT_SIZE-1)
    axes[1, 1].grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.3, color='gray')
    axes[1, 1].set_axisbelow(True)
    axes[1, 1].set_ylim(0, 1.1)
    
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_dir / 'fig1_dataset_statistics.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print("✅ Created fig1_dataset_statistics.png")

def rename_figures():
    """Rename all figures to match LaTeX file."""
    print("\nRenaming figures to match LaTeX file...")
    
    rename_map = {
        'fig_preprocessing_pipeline.png': 'fig2_preprocessing_pipeline.png',
        'fig_model_flow.png': 'fig3_model_comparison.png',
        'fig_accuracy_comparison.png': 'fig4_accuracy_comparison.png',
        'fig_confusion_matrix.png': 'fig5_confusion_matrix.png',
        'fig_feature_importance.png': 'fig6_feature_importance.png',
    }
    
    for old_name, new_name in rename_map.items():
        old_path = output_dir / old_name
        new_path = output_dir / new_name
        if old_path.exists():
            old_path.rename(new_path)
            print(f"✅ Renamed {old_name} → {new_name}")
        else:
            # Try from input_dir
            old_path = input_dir / old_name
            if old_path.exists():
                import shutil
                shutil.copy(old_path, new_path)
                print(f"✅ Copied {old_name} → {new_name}")

def main():
    """Create merged figure and rename all figures."""
    print("="*60)
    print("Creating Merged Figure and Renaming Files")
    print("="*60)
    
    setup_ieee_style()
    create_fig1_dataset_statistics()
    rename_figures()
    
    print("\n" + "="*60)
    print("✅ All figures ready for LaTeX!")
    print("="*60)
    print("\nFinal figure files:")
    for i in range(1, 7):
        fig_file = output_dir / f'fig{i}_*.png'
        matches = list(output_dir.glob(f'fig{i}_*.png'))
        if matches:
            print(f"  - {matches[0].name}")

if __name__ == "__main__":
    main()


