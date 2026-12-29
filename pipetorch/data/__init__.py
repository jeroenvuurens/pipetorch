from .dframe import DFrame, GroupedDFrame, to_numpy, show_warning
from .databunch import Databunch
from .textcollection import TextCollection
from .datasets import wine_quality, telco_churn, movielens_ratings, movielens_movies, movielens_users, dam_outflow, boston_housing_prices, iris, bank_marketing, auto_mpg, big_mart_sales, advertising_sales, titanic, indian_liver, air_passengers, ames_housing, diamonds, california, occupancy, ag_news, ames_housing, boston_housing_prices, heart_disease, hotel_booking, hotel_test, hotel_test_score, bbc_news, speeddate, realestate
from .imagedframe import ImageDFrame, ImageDatabunch
from .imagedatasets import mnist, mnist3, crawl_images, filter_images, image_folder, create_path, cifar, fashionmnist
from .helper import read_excel, read_from_function, read_from_package, train_test_split_stratified, scale_standard, create_dummies, create_dl, concat_odd_even, read_from_kaggle, plot_boundaries, meshgrid, to_numpy, read_all_from_kaggle, generate
from pipetorch.helper import path_user, path_shared
from .kagglereader import create_kaggle_authentication, Kaggle
from .transformabledataset import TransformationXY, TransformableDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

datasets = path_user
datasetsshared = path_shared
