from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('review_pr/', views.review_pr, name='review_pr'),
]