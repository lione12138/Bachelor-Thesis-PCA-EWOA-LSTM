import pandas as pd
from statsmodels.tsa import stattools
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import ticker

def choose_date_period(sign, start_date, end_date, *data):        # 筛选数据周期
    result = None
    for dataset in data:
        filtered_data = dataset[(dataset[sign] >= start_date) & (dataset[sign] <= end_date)]
        if result is None:
            result = filtered_data
        else:
            result = pd.merge(result, filtered_data, how='inner', on=sign)
    return result

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决坐标轴负号'-'显示为方块的问题

# # 创建时间序列数据
# sign = "年月"; start_date = 196101; end_date = 200212           # 筛时间周期的参数
# pca_data = pd.read_excel(r"C:\Users\Liuhuang\Desktop\code\Dissertation-code\pca_data.xlsx")         # 读数据
# # pca_data = df
# precipitation_data = pd.read_excel(r"C:\Users\Liuhuang\Desktop\code\Dissertation-code\面平均降雨.xlsx")
# runoff_data = pd.read_excel(r"C:\Users\Liuhuang\Desktop\雅砻江资料\径流\代码用总月径流.xlsx")
# data = choose_date_period(sign, start_date, end_date, pca_data, precipitation_data, runoff_data)    # 筛时间周期 & 合并数据
# print(data)
# data = data.drop(["PC5","PC6","PC7","PC8","PC9","PC10","PC11","PC12","PC13","PC14","PC15","年月"],axis=1)

# nlags = 20         # 设置最长滞时
# mean_cor = []
# for time_step in range(1,nlags):
#     data1 = data.copy()  
#     data1["桐子林"] = data1["桐子林"].shift(time_step)        # 复制月径流列并向后延迟n行
#     data1 = data1.drop(data1.index[:time_step])                    # 删掉延时缺数据的行

#     correlation_matrix = data1.corr().abs()                      # 计算互相关系数
#     mean_cor.append(np.mean(correlation_matrix.iloc[-3]))
# print(mean_cor)

# '''画每个滞时的相关系数均值图'''
# x = list(range(1,nlags))
# y = mean_cor
# fig, ax = plt.subplots(figsize=(12, 5))     # 创建图表
# ax.plot(x, y, marker='o')
# ax.set_xlabel('前滞期/月',fontsize = 14)        # 添加坐标轴标题
# ax.set_ylabel('相关系数绝对值均值',fontsize = 14)
# for i, yi in enumerate(mean_cor):       # 在每个点上显示纵坐标值
#     ax.text(x[i], yi, f"{yi:.2f}", ha='center', va='bottom')
# ax.tick_params(which='both', direction='in')    # 设置刻度在内部
# plt.show()
# '''画每个滞时的相关系数均值图'''





# correlation_matrix = data.corr()                       # 计算互相关系数
# mean_pca_cor.append(np.mean(correlation_matrix.iloc[-1][:-4]))
# mean_qp_cor.append(np.mean(correlation_matrix.iloc[-1][-4:-1]))
# 绘制相关系数矩阵的热力图
# plt.figure(figsize=(12, 12))
# sns.heatmap(correlation_matrix, annot=True, cmap='RdYlBu')
# plt.title('Correlation Matrix')
# plt.show()

# # 计算ACF和PACF
# acf = stattools.acf(data["月径流"], nlags=20)       # nlags是最大延时
# pacf = stattools.pacf(data["月径流"], nlags=20)

# # 绘制ACF和PACF图
# fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9))

# # 绘制ACF图
# ax1.stem(range(len(acf)), acf, use_line_collection=True)
# ax1.set_xlabel('Lag')
# ax1.set_ylabel('ACF')
# ax1.set_title('Autocorrelation Function (ACF)')

# # 绘制PACF图
# ax2.stem(range(len(pacf)), pacf, use_line_collection=True)
# ax2.set_xlabel('Lag')
# ax2.set_ylabel('PACF')
# ax2.set_title('Partial Autocorrelation Function (PACF)')

# plt.tight_layout()
# plt.savefig("ACF&PACF.jpg")
# plt.show()






'''利用还没pca过的气象数据 计算相关系数'''
df = pd.read_excel(r"C:\Users\Liuhuang\Desktop\雅砻江资料\大气环流\130项新环流指数.xls")
df.columns = df.columns.astype(str)         #共有130列
df = df.drop(df.index[0])     #扔掉 年月 那一行空行
df = df.drop(df.columns[[74,76,79,89, 94, 95, 97, 98, 99,100,101,102,103]], axis=1)     #扔掉99，100两列都是NAN的
df = df.drop(df.columns[34:45], axis=1)     #扔掉99，100两列都是NAN的
variances = df.var()  # 计算每一列数据的方差
# print(variances)  # 输出每一列数据的方差
selected_columns = variances[variances >= 10000].index       # 选择方差大于等于10000的列
df = df[selected_columns]                                   # 保留方差大于等于10000的列
# # 将方差结果写入Excel文件
# with pd.ExcelWriter(r"C:\Users\Liuhuang\Desktop\code\Dissertation-code\方差初筛.xlsx") as writer:
#     df.var().to_excel(writer)
'''利用还没pca过的气象数据 计算相关系数'''

# 创建时间序列数据
sign = "年月"; start_date = 196101; end_date = 201112           # 筛时间周期的参数
pca_data = df
precipitation_data = pd.read_excel(r"C:\Users\Liuhuang\Desktop\code\Dissertation-code\面平均降雨.xlsx")
runoff_data = pd.read_excel(r"C:\Users\Liuhuang\Desktop\雅砻江资料\径流\代码用总月径流(无桐子林).xlsx")
data = choose_date_period(sign, start_date, end_date, pca_data, precipitation_data, runoff_data)    # 筛时间周期 & 合并数据
data = data.drop(["年月"],axis=1)

# nlags = 20          # 设置最长滞时
# mean_pca_cor = []
# mean_qp_cor = []
# for time_step in range(1, nlags):
#     data1 = data.copy()  
#     data1["二滩"] = data1["二滩"].shift(time_step)        # 复制月径流列并向后延迟n行
#     data1 = data1.drop(data1.index[:time_step])                    # 删掉延时缺数据的行
#     correlation_matrix = data1.corr().abs()                      # 计算互相关系数

#     mean_pca_cor.append(np.mean(correlation_matrix.iloc[-2][:-4]))          # 二滩站在-2的位置
#     mean_qp_cor.append(np.mean(correlation_matrix.iloc[-2][-4:-1]))

# # data["桐子林"] = data["桐子林"].shift(32)        # 复制月径流列并向后延迟n行
# # data = data.drop(data.index[:32])                    # 删掉延时缺数据的行    
# # print(data)


# '''画每个滞时的相关系数均值图'''
# x = list(range(1, nlags))
# y1 = mean_pca_cor
# y2 = mean_qp_cor
# fig, ax = plt.subplots(figsize=(12, 5))     # 创建图表
# ax.plot(x, y1, marker='o', label = "大气环流因子项")
# ax.plot(x, y2, marker='o', label = "水文气象因子项")
# ax.set_xlabel('前滞期/月',fontsize = 14)        # 添加坐标轴标题
# ax.set_ylabel('相关系数绝对值均值',fontsize = 14)
# for i, y1 in enumerate(mean_pca_cor):       # 在每个点上显示纵坐标值
#     ax.text(x[i], y1, f"{y1:.2f}", ha='center', va='bottom')
# for i, y2 in enumerate(mean_qp_cor):       # 在每个点上显示纵坐标值
#     ax.text(x[i], y2, f"{y2:.2f}", ha='center', va='bottom')

# ax.set_xticks(x)
# ax.set_xlim(0, nlags)
# ax.set_ylim(0, 1.0)
# ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
# ax.legend()

# ax.tick_params(which='both', direction='in')    # 设置刻度在内部
# plt.show()
# '''画每个滞时的相关系数均值图'''

'''输出前滞期为11个月时候的相关系数值'''
time_step = 11
data1 = data.copy()  
data1["二滩"] = data1["二滩"].shift(time_step)        # 复制月径流列并向后延迟n行
data1 = data1.drop(data1.index[:time_step])                    # 删掉延时缺数据的行
correlation_matrix = data1.corr().abs()                      # 计算互相关系数
# 将方差结果写入Excel文件
with pd.ExcelWriter(r"C:\Users\Liuhuang\Desktop\code\Dissertation-code\相关系数值.xlsx") as writer:
    correlation_matrix.iloc[-2].to_excel(writer)


