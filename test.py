import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 设置随机数种子以确保可重复性
np.random.seed(42)

# 生成100个随机数据点
x = np.random.rand(100) * 100  # 随机x坐标
y = 2 * x + 1 + np.random.randn(100) * 5  # 线性关系加上噪声

# 使用线性回归模型拟合数据
model = LinearRegression()
model.fit(x.reshape(-1, 1), y)

# 创建一个用于展示拟合效果的数据点
x_fit = np.linspace(0, 100, 1000).reshape(-1, 1)

# 使用线性回归模型预测这些点
y_fit = model.predict(x_fit)

# 绘制散点图
plt.figure(figsize=(10, 6))
plt.scatter(x, y, label='原始数据点', color='blue')
# 绘制拟合直线
plt.plot(x_fit[:, 0], y_fit, label='线性回归拟合', color='red')
plt.title('线性回归示例')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()